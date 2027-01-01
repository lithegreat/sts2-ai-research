# STS2 Co-op Research

Multiplayer co-op training for the [SpireNet](https://github.com/YuuLuo/spirenet) model in Slay the Spire 2.
The player mod that ships these models lives in [lithegreat/sts2-ai](https://github.com/lithegreat/sts2-ai).

## Setup

```bash
git submodule update --init --recursive
uv sync
```

Training also needs local files that are not in git: the game assemblies (`third_party/spirenet/host/game`,
`host/publicized`), the built SpireHost (`host/out`, `host/vocab/catalog.json`) and native modules
(`py/spire/*.so` / `*.pyd`), the SpireNet specialist weights for grafting (`.tools/spirenet-weights`), and
`runtime/game/data_sts2_windows_x86_64/steam_api64.dll` for the Steam presence text.

## Use

```bash
cd python && ../.venv/bin/python -m pytest -q && cd ..
PYTHONPATH=python .venv/bin/python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_universal_a10_all6 --profile full_universal_wsl --party-mode mixed
PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_monitor --port 8765   # http://127.0.0.1:8765/
```

See [docs/README.md](docs/README.md) for the documentation index (Chinese): [docs/TRAINING_REPORT.md](docs/TRAINING_REPORT.md),
[docs/SPIRENET_COOP.md](docs/SPIRENET_COOP.md) and [docs/MONITORING.md](docs/MONITORING.md).

## Model store

A new best model that passes the blind-eval gate is saved to `models/`. The directory is ignored by git, so back
it up. The mod repository reads it from `../sts2-ai-research/models` when it is released; keep the two
checkouts side by side or set `STS2_MODEL_STORE`.

## License

GPL-3.0-or-later. Third-party attributions: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
