"""Save co-op checkpoints that pass the blind-eval gate into the local model store.

The autopilot calls :func:`publish` on every new best; ``python -m sts2_rl.coop_gate`` does the same by hand.
The store (``models/``, ignored by git) is the only thing shared with the mod repository, which reads it
when it is released. One entry::

    models/coop-u<updates>-<sha12>/
        card.json                  format, slot, file hashes, blind eval, source commits
        best_coop_4p_a10.pt        inference weights only; the file name ends up inside the exported .snm
        outcome_head.pt            only if the evaluated model uses a refitted win / floors head
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from hashlib import file_digest
from pathlib import Path
from typing import Any, Callable

from .spirenet_common import DEFAULT_LOC_JSON, DEFAULT_RUN_ROOT, REPO_ROOT

MODEL_STORE = Path(os.environ.get("STS2_MODEL_STORE") or REPO_ROOT / "models")
# The third-party universal co-op checkpoint is the bar the first "coop" entry has to clear.
UNIVERSAL_MANIFEST = REPO_ROOT / "schemas" / "spirenet" / "universal_release.json"
CARD = "card.json"
CARD_FORMAT = 1
EVAL_KEYS = ("updates", "ascension", "games", "wins", "win_rate", "mean_floor", "by_party")

# Slot -> (run directories, best checkpoint file name)
SLOTS: dict[str, tuple[tuple[str, ...], str]] = {
    "coop": (("spirenet_coop_universal_a10_all6", "spirenet_coop_a10_all6"), "best_coop_4p_a10.pt"),
    "coop_2p": (
        ("spirenet_coop_2p_universal_a10_all6", "spirenet_coop_2p_v22_a10_all6", "spirenet_coop_2p_a10_all6"),
        "best_coop_2p_a10.pt",
    ),
}


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _checkpoint_updates(checkpoint: Path) -> int:
    import torch

    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return int(meta.get("counters", {}).get("updates", -1))


def checkpoint_eval(checkpoint: Path, read_updates: Callable[[Path], int] = _checkpoint_updates) -> dict[str, Any] | None:
    """Blind-eval record of exactly this checkpoint: its sidecar, else the matching ``autopilot_eval.jsonl`` row."""
    updates = read_updates(checkpoint)
    sidecar = checkpoint.with_suffix(".eval.json")
    if sidecar.is_file():
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        if int(record.get("updates", -2)) == updates:
            return record
    log = checkpoint.parent.parent / "autopilot_eval.jsonl"
    found = None
    if log.is_file():
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(record.get("updates", -2)) == updates:
                found = record
    return found


def _wilson_lower(record: dict[str, Any], z: float = 1.96) -> float:
    games = int(record["games"])
    p = int(record.get("wins", 0)) / games
    spread = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    return (p + z * z / (2 * games) - spread) / (1 + z * z / games)


def latest_entry(store: Path, slot: str) -> dict[str, Any] | None:
    cards = [json.loads(path.read_text(encoding="utf-8")) for path in store.glob(f"*/{CARD}")
             if not path.parent.name.startswith(".")]
    return max((card for card in cards if card["slot"] == slot), key=lambda card: card["created"], default=None)


def rejection(store: Path, slot: str, record: dict[str, Any], manifest: Path = UNIVERSAL_MANIFEST) -> str | None:
    """Why this evaluated model must not be saved, or None if it beats what is already there.

    Models are compared by the 95% Wilson lower bound of their win rate, so a lucky short panel
    cannot outrank a long one. A 2P model must also beat the co-op model it would replace in 2P.
    """
    if not record.get("games"):
        return "no blind-eval record"
    universal = json.loads(manifest.read_text(encoding="utf-8"))["eval"]
    best = latest_entry(store, slot)
    bar = best["eval"] if best else universal if slot == "coop" else None
    if bar and _wilson_lower(record) <= _wilson_lower(bar):
        name = best["name"] if best else "the universal model"
        return f"not stronger than {name}"
    if slot == "coop_2p":
        coop = latest_entry(store, "coop")
        fallback = ((coop["eval"] if coop else universal).get("by_party") or {}).get("2p")
        if fallback and fallback["win_rate"] >= float(record["win_rate"]):
            return f"the co-op model already scores {fallback['win_rate']:.1%} in 2P"
    return None


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _copy_training_config(checkpoint: Path, folder: Path) -> None:
    """The run's config history, plus the snapshot that was in effect when the checkpoint was saved."""
    run_dir = checkpoint.parent.parent
    history = run_dir / "config_history.jsonl"
    if not history.is_file():
        return
    shutil.copyfile(history, folder / history.name)
    saved_at = checkpoint.stat().st_mtime
    prepared: dict[str, Any] = {}
    for line in history.read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") == "config_prepared" and record.get("t", 0) <= saved_at:
            prepared = record
    for name, saved_as in (
        (f"configs/{prepared.get('config_hash')}.json", "config.json"),
        (prepared.get("git_diff"), "uncommitted.patch"),
    ):
        if name and (run_dir / name).is_file():
            shutil.copyfile(run_dir / name, folder / saved_as)


def publish(
    checkpoint: Path,
    record: dict[str, Any],
    slot: str,
    store: Path = MODEL_STORE,
    dry_run: bool = False,
    manifest: Path = UNIVERSAL_MANIFEST,
) -> str:
    """Save the checkpoint as a new store entry if it passes the gate; returns what happened."""
    if reason := rejection(store, slot, record, manifest):
        return f"not saved to the model store: {reason}"

    import torch

    source_sha = file_sha256(checkpoint)
    name = f"{slot}-u{int(record.get('updates', 0))}-{source_sha[:12]}"
    if (store / name).exists():
        return f"already in the model store as {name}"
    if dry_run:
        return f"would save {name}"

    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    updates = int(source.get("counters", {}).get("updates", -1))
    if updates != int(record.get("updates", -2)) or file_sha256(checkpoint) != source_sha:
        raise ValueError(f"{checkpoint} does not match the eval record (changed since it was evaluated?)")
    weights = "ema" if source.get("ema") else "model"
    slim = {key: source[key] for key in ("format", "config", "counters", weights) if key in source}
    slim["extra"] = {key: value for key, value in source.get("extra", {}).items() if key not in ("vocab", "catalog")}

    store.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=".tmp-", dir=store))
    try:
        torch.save(slim, folder / checkpoint.name)
        card: dict[str, Any] = {
            "format": CARD_FORMAT,
            "name": name,
            "slot": slot,
            "created": time.time(),
            "checkpoint": {"file": checkpoint.name, "sha256": file_sha256(folder / checkpoint.name)},
            "eval": {key: record[key] for key in EVAL_KEYS if key in record},
            # Observations are encoded with these tables, so the mod has to export with the same ones.
            "localization_sha256": file_sha256(DEFAULT_LOC_JSON),
            "commits": {
                "research": _git_commit(REPO_ROOT),
                "spirenet": _git_commit(REPO_ROOT / "third_party" / "spirenet"),
                "core": _git_commit(REPO_ROOT / "third_party" / "sts2-ai-core"),
            },
        }
        if head := record.get("outcome_head"):
            shutil.copyfile(head, folder / "outcome_head.pt")
            card["outcome_head"] = {"file": "outcome_head.pt", "sha256": file_sha256(folder / "outcome_head.pt")}
        _copy_training_config(checkpoint, folder)
        (folder / CARD).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
        os.replace(folder, store / name)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return f"saved to the model store as {name}"


def best_run_checkpoint(
    run_root: Path, slot: str, read_updates: Callable[[Path], int] = _checkpoint_updates
) -> tuple[Path, dict[str, Any]] | None:
    """The strongest evaluated best checkpoint among the runs of a slot."""
    runs, file_name = SLOTS[slot]
    found = []
    for run in runs:
        checkpoint = run_root / run / "ckpt" / file_name
        if not checkpoint.is_file():
            continue
        record = checkpoint_eval(checkpoint, read_updates)
        if record and record.get("games"):
            found.append((checkpoint, record))
    return max(found, key=lambda item: (_wilson_lower(item[1]), item[1].get("mean_floor", 0.0)), default=None)


def main() -> int:
    ap = argparse.ArgumentParser(description="Save the best evaluated co-op checkpoints into the local model store.")
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--store", type=Path, default=MODEL_STORE)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for slot in SLOTS:
        best = best_run_checkpoint(args.run_root.resolve(), slot)
        if best is None:
            print(f"{slot}: no evaluated checkpoint")
            continue
        try:
            print(f"{slot}: {publish(*best, slot, args.store.resolve(), args.dry_run)}")
        except (OSError, ValueError) as exc:
            raise SystemExit(f"ERROR: {exc}") from None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
