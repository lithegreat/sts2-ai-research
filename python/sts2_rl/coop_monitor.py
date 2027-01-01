"""Human-friendly live web dashboard for SpireNet Co-op training (2P / 3P / 4P / mixed).

Zero third-party dependencies (Python stdlib ``http.server`` + self-contained dark-mode HTML/SVG).
Reads existing run artifacts (``autopilot_state.json``, ``autopilot_eval.jsonl``, ``metrics.jsonl``,
``episodes.jsonl``, ``sampling.active.json``, ``config.json``) strictly read-only via bounded tail
reads so it adds negligible overhead alongside live training.

Usage (from repo root):
    PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_monitor --port 8765
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .coop_config import PROFILE_PRESET_MAP, resolve_preset_triad
from .spirenet_common import ALL_ROLES, DEFAULT_RUN_ROOT, REPO_ROOT

ROLE_ZH: dict[str, str] = {
    "IRONCLAD": "铁甲战士",
    "SILENT": "静默猎手",
    "DEFECT": "故障机器人",
    "REGENT": "储君",
    "NECROBINDER": "亡灵契约师",
    "FOOL": "愚者",
}

ROLE_SHORT_ZH: dict[str, str] = {
    "IRONCLAD": "铁甲",
    "SILENT": "猎手",
    "DEFECT": "鸡煲",
    "REGENT": "储君",
    "NECROBINDER": "亡灵",
    "FOOL": "愚者",
}

SOURCE_ZH: dict[str, str] = {
    "normal": "普通",
    "hard_fork": "难局分叉",
    "rare_fork": "稀有胜局",
    "hard_seed": "败种重放",
}

KIND_ZH: dict[str, str] = {
    "COMBAT": "战斗",
    "CARD_SELECT": "手牌",
    "CARD_REWARD": "选牌",
    "SHOP": "商店",
    "REST": "火堆",
    "MAP": "路线",
    "EVENT": "事件",
    "REWARD": "奖励",
    "TREASURE": "宝箱",
    "CRYSTAL": "水晶",
}

_GPU_CACHE: tuple[float, dict[str, Any]] = (0.0, {})
_JSONL_TAIL_CACHE: dict[tuple[str, int], tuple[int, int, list[dict[str, Any]]]] = {}
_JSONL_TAIL_CACHE_MAX = 16


def _gpu_info() -> dict[str, Any]:
    """Query local NVIDIA GPU VRAM / utilization / temperature via nvidia-smi (5s cached, fail-safe)."""
    global _GPU_CACHE
    now = time.monotonic()
    if now - _GPU_CACHE[0] < 5.0:
        return dict(_GPU_CACHE[1])
    exe = shutil.which("nvidia-smi")
    if not exe and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        exe = "/usr/lib/wsl/lib/nvidia-smi"
    out: dict[str, Any] = {}
    if exe:
        try:
            res = subprocess.run(
                [exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=1.5, check=False,
            )
            line = (res.stdout or "").strip().splitlines()[0] if res.returncode == 0 and res.stdout.strip() else ""
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7:
                out = {
                    "name": parts[0],
                    "mem_used_mb": int(float(parts[1])),
                    "mem_total_mb": int(float(parts[2])),
                    "util_pct": int(float(parts[3])),
                    "mem_util_pct": int(float(parts[4])),
                    "power_w": round(float(parts[5]), 1),
                    "temp_c": int(float(parts[6])),
                }
        except Exception:
            out = {}
    _GPU_CACHE = (now, out)
    return dict(out)


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    mid = p + z * z / (2.0 * n)
    half = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n)))
    return max(0.0, (mid - half) / denom), min(1.0, (mid + half) / denom)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_jsonl_tail(path: Path, max_bytes: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        st = path.stat()
        key = (str(path.resolve()), int(max_bytes))
        cached = _JSONL_TAIL_CACHE.get(key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            truncated = size > max_bytes
            fh.seek(max(0, size - max_bytes))
            raw = fh.read().decode("utf-8", errors="ignore")
        lines = raw.splitlines()
        if truncated and lines:
            lines = lines[1:]
        out: list[dict[str, Any]] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
        if len(_JSONL_TAIL_CACHE) >= _JSONL_TAIL_CACHE_MAX:
            _JSONL_TAIL_CACHE.pop(next(iter(_JSONL_TAIL_CACHE)))
        _JSONL_TAIL_CACHE[key] = (st.st_mtime_ns, st.st_size, out)
        return out
    except Exception:
        return []


def _read_jsonl_all(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
    except Exception:
        pass
    return out


def _mem_info_gb() -> dict[str, float]:
    out: dict[str, float] = {}
    if sys.platform.startswith("linux") and Path("/proc/meminfo").is_file():
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"):
                    out[parts[0][:-1]] = round(int(parts[1]) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    return out


def _trainer_swap_gb(trainer_pids: list[int]) -> float | None:
    """Sum Linux VmSwap (in GiB) across ``spire.train`` and its direct child workers."""
    if not sys.platform.startswith("linux") or not trainer_pids:
        return None
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    roots = set(int(p) for p in trainer_pids)
    total_kb = 0
    found = False
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            txt = (entry / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        ppid = -1
        swap_kb = 0
        for line in txt.splitlines():
            if line.startswith("PPid:"):
                try:
                    ppid = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("VmSwap:"):
                try:
                    swap_kb = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
        if pid in roots or ppid in roots:
            total_kb += swap_kb
            found = True
    return round(total_kb / (1024.0 * 1024.0), 2) if found else None


def _detect_run_processes(run_name: str) -> dict[str, Any]:
    """Inspect ``/proc`` on Linux to detect live trainer / autopilot / eval subprocesses for ``run_name``."""
    info: dict[str, Any] = {
        "trainer_pids": [],
        "autopilot_pids": [],
        "eval_pids": [],
        "eval_every_updates": 240,
        "target_win_rate": None,
        "target_2p_win_rate": None,
        "party_mode_arg": None,
    }
    if not sys.platform.startswith("linux"):
        return info
    proc = Path("/proc")
    if not proc.is_dir():
        return info
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not cmd or run_name not in cmd or "copilot-detached-supervisor" in cmd:
            continue
        pid = int(entry.name)
        if "spire.train" in cmd:
            info["trainer_pids"].append(pid)
        elif "spirenet_coop_autopilot" in cmd:
            if "--eval-only" in cmd:
                info["eval_pids"].append(pid)
            else:
                info["autopilot_pids"].append(pid)
                toks = cmd.split()
                for i, tok in enumerate(toks[:-1]):
                    if tok == "--eval-every-updates":
                        try:
                            info["eval_every_updates"] = int(toks[i + 1])
                        except ValueError:
                            pass
                    elif tok == "--target-win-rate":
                        try:
                            info["target_win_rate"] = float(toks[i + 1])
                        except ValueError:
                            pass
                    elif tok == "--target-2p-win-rate":
                        try:
                            info["target_2p_win_rate"] = float(toks[i + 1])
                        except ValueError:
                            pass
                    elif tok == "--party-mode":
                        info["party_mode_arg"] = toks[i + 1]
    return info


def _party_size(lineup: str) -> int:
    if not lineup:
        return 0
    return len([x for x in str(lineup).split("+") if x])


def _infer_party_mode(
    state: dict[str, Any],
    sampling: dict[str, Any],
    proc_info: dict[str, Any],
    party_counts: dict[int, int],
) -> str:
    if proc_info.get("party_mode_arg") in ("2p", "4p", "mixed"):
        return str(proc_info["party_mode_arg"])
    panel = str(state.get("eval_panel") or "")
    for m in ("2p", "4p", "mixed"):
        if f":{m}:" in panel:
            return m
    lu_sizes = {_party_size(lu) for lu, _ in (sampling.get("lineups") or [])}
    lu_sizes.discard(0)
    if lu_sizes == {2}:
        return "2p"
    if lu_sizes == {4}:
        return "4p"
    if len(lu_sizes) > 1:
        return "mixed"
    active = {k for k, v in party_counts.items() if v > 0}
    if active == {2}:
        return "2p"
    if active == {4}:
        return "4p"
    return "mixed"


def discover_runs(run_root: Path) -> list[dict[str, Any]]:
    """Discover SpireNet co-op run directories sorted by most recently active."""
    if not run_root.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for d in sorted(run_root.iterdir()):
        if not d.is_dir():
            continue
        if not any((d / f).is_file() for f in ("metrics.jsonl", "autopilot_state.json", "autopilot_eval.jsonl", "config.json")):
            continue
        state = _read_json(d / "autopilot_state.json")
        sampling = _read_json(d / "sampling.active.json") or _read_json(d / "sampling.json")
        proc = _detect_run_processes(d.name)
        mtime = 0.0
        for f in ("metrics.jsonl", "autopilot_state.json", "autopilot_eval.jsonl", "episodes.jsonl"):
            p = d / f
            if p.is_file():
                mtime = max(mtime, p.stat().st_mtime)
        mode = _infer_party_mode(state, sampling, proc, {})
        runs.append(
            {
                "name": d.name,
                "party_mode": mode,
                "running": bool(proc["trainer_pids"] or proc["autopilot_pids"] or proc["eval_pids"]),
                "best_eval_wr": state.get("best_eval_wr"),
                "latest_updates": state.get("latest_updates", 0),
                "mtime": mtime,
            }
        )
    runs.sort(key=lambda r: (1 if r["running"] else 0, r["mtime"]), reverse=True)
    return runs


def _detect_specialist_baseline(run_root: Path, run_dir: Path, party_mode: str) -> dict[str, Any] | None:
    if party_mode == "2p":
        p = run_root / "specialist_baseline_2p.json"
        if p.is_file():
            d = _read_json(p)
            sp = d.get("specialists") or {}
            if "win_rate" in sp:
                return {
                    "label": "6 角色单人 v2.2 专精直接拼队基线 (2P)",
                    "win_rate": float(sp["win_rate"]),
                    "wins": int(sp.get("wins", 0)),
                    "games": int(sp.get("games", 0)),
                }
    p4 = run_dir / "specialist_4p_a10_baseline.json"
    if p4.is_file():
        d = _read_json(p4)
        if "win_rate" in d:
            return {
                "label": "6 角色单人专精基线 (4P)",
                "win_rate": float(d["win_rate"]),
                "wins": int(d.get("wins", 0)),
                "games": int(d.get("games", 0)),
            }
    return None


def _compute_survival_funnel(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build Act-by-Act tower survival funnel from completed normal A10 episodes."""
    n = len(episodes)
    if n == 0:
        return []
    wins = sum(1 for e in episodes if e.get("result") == "win")

    def reached(pred_fn: Any) -> int:
        return sum(1 for e in episodes if e.get("result") == "win" or pred_fn(e))

    stages = [
        ("出发 (1层)", n),
        ("活过一幕道中 (≥16层)", reached(lambda e: int(e.get("floor", 0)) >= 16)),
        ("击杀一幕 Boss (≥17层)", reached(lambda e: int(e.get("floor", 0)) >= 17)),
        ("活过二幕道中 (≥31层)", reached(lambda e: int(e.get("floor", 0)) >= 31)),
        ("击杀二幕 Boss (≥32层)", reached(lambda e: int(e.get("floor", 0)) >= 32)),
        ("见到三幕 Boss (≥45层)", reached(lambda e: int(e.get("floor", 0)) >= 45)),
        ("打到最终双 Boss (≥46层)", reached(lambda e: int(e.get("floor", 0)) >= 46)),
        ("成功通关 (胜)", wins),
    ]
    out: list[dict[str, Any]] = []
    prev = n
    for label, cnt in stages:
        drop = max(0, prev - cnt)
        out.append(
            {
                "label": label,
                "count": cnt,
                "pct": round(cnt / n, 4),
                "drop": drop,
                "drop_pct": round(drop / n, 4),
            }
        )
        prev = cnt
    return out


def _health_lights(
    *,
    phase: str,
    dec_s: float | None,
    peak_dec_s: float | None = None,
    gpu_busy_frac: float | None = None,
    kept_s: float | None,
    epochs: int = 1,
    host_p99: float | None,
    approx_kl: float | None,
    kl_scale: float | None,
    explained_variance: float | None,
    rloo_rate: float | None,
    rloo_enabled: bool,
    mem_avail_gb: float | None,
    staleness: float | None,
    gpu: dict[str, Any] | None = None,
    cuda_reserved_mb: float | None = None,
    distil: dict[str, Any] | None = None,
    lr: float | None = None,
    warmup_updates: int = 0,
    latest_updates: int = 0,
    swap_used_gb: float | None = None,
    trainer_swap_gb: float | None = None,
    stepper: dict[str, Any] | None = None,
    macro_2p: dict[str, Any] | None = None,
    config_drift: list[str] | None = None,
) -> list[dict[str, Any]]:
    lights: list[dict[str, Any]] = []

    def add(title: str, value: str, level: str, hint: str) -> None:
        lights.append({"title": title, "value": value, "level": level, "hint": hint})

    if phase == "compiling":
        add("计算图编译", "编译中", "warn", "新增控制模块或冷缓存时需 ~20-30 分钟一次性编译")
    if gpu and gpu.get("mem_total_mb"):
        used_gb = gpu["mem_used_mb"] / 1024.0
        tot_gb = gpu["mem_total_mb"] / 1024.0
        ratio = used_gb / max(0.1, tot_gb)
        pwr = gpu.get("power_w")
        mem_bw = gpu.get("mem_util_pct")
        wddm_stall = (
            ratio >= 0.78
            and gpu.get("util_pct", 0) >= 80
            and isinstance(mem_bw, (int, float)) and mem_bw <= 15
            and isinstance(pwr, (int, float)) and pwr <= 105.0
        )
        lvl = "bad" if (ratio >= 0.92 or wddm_stall) else ("warn" if ratio >= 0.84 else "ok")
        pwr_txt = f" · {pwr:.0f}W" if isinstance(pwr, (int, float)) else ""
        bw_txt = f" · 带宽 {mem_bw}%" if isinstance(mem_bw, (int, float)) else ""
        res_txt = f" · 训练器保留 {cuda_reserved_mb / 1024.0:.1f}GB" if isinstance(cuda_reserved_mb, (int, float)) else ""
        extra_hint = "⚠ 检测到 WDDM 显存换页悬崖！" if wddm_stall else f"{gpu.get('name', 'GPU')} · 温度 {gpu.get('temp_c', '--')}°C{bw_txt}{res_txt}"
        add("GPU 显存 / 功耗", f"{used_gb:.1f}/{tot_gb:.1f}GB · {gpu['util_pct']}%{pwr_txt}", lvl, extra_hint)
    if stepper and isinstance(stepper.get("captures"), (int, float)):
        active_g = int(stepper.get("graph_shapes", 0) or 0)
        caps = int(stepper.get("captures", 0) or 0)
        sup = int(stepper.get("superseded_graphs", max(0, caps - active_g)) or 0)
        recl = int(stepper.get("pool_reclaims", 0) or 0)
        lvl = "bad" if sup >= 48 else ("warn" if sup >= 24 else "ok")
        add("CUDA 图池", f"活跃 {active_g} · 废弃 {sup}", lvl, f"累计捕获 {caps} · 已自动回收 {recl} 次（≥24 触发回收检查，≥48 强制回收）")
    if dec_s is not None:
        # In multi-epoch training, GPU training takes 65-80% of wall time so mean Actor dps is lower while
        # GPU remains well-fed. Judge green when either raw dps >= 900 or GPU is >=65% busy with healthy peak.
        fed_well = (
            gpu_busy_frac is not None
            and gpu_busy_frac >= 0.65
            and (peak_dec_s is None or peak_dec_s >= 850)
        )
        lvl = "ok" if (dec_s >= 900 or fed_well) else ("warn" if dec_s >= 450 else "bad")
        pk_txt = f" (峰值 {peak_dec_s:,.0f})" if (peak_dec_s is not None and peak_dec_s > dec_s * 1.15) else ""
        busy_txt = f" · GPU 忙碌 {gpu_busy_frac * 100:.0f}%" if gpu_busy_frac is not None else ""
        add("采样吞吐", f"{dec_s:,.0f} 步/秒", lvl, f"均速 {dec_s:,.0f}{pk_txt}{busy_txt}")
    if kept_s is not None:
        lvl = "ok" if kept_s >= 600 else ("warn" if kept_s >= 400 else "bad")
        ep_txt = f"（已计入 {epochs} epochs）" if epochs > 1 else ""
        add("有效反传", f"{kept_s:,.0f} 样本/秒", lvl, f"实际参与梯度反传的样本速率{ep_txt}")
    if lr is not None:
        if warmup_updates > 0 and latest_updates < warmup_updates:
            add("学习率 (热身)", f"{lr:.2e} ({latest_updates}/{warmup_updates})", "warn",
                f"前 {warmup_updates} 步线性热身以保护初始权重")
        else:
            add("当前学习率", f"{lr:.2e}", "ok", "已进入稳态学习率")
    if host_p99 is not None:
        lvl = "ok" if host_p99 <= 80 else ("warn" if host_p99 <= 250 else "bad")
        add("Host P99 延迟", f"{host_p99:.0f} ms", lvl, "Linux epoll 正常 <80ms，混跑 4P 略高属正常")
    if approx_kl is not None:
        scale_str = f" (倍率 {kl_scale:.2f})" if kl_scale is not None else ""
        lvl = "ok" if (approx_kl <= 0.008 and (kl_scale is None or kl_scale >= 0.85)) else ("warn" if approx_kl <= 0.015 else "bad")
        add("策略更新 KL", f"{approx_kl:.4f}{scale_str}", lvl, "健康区间 0.002-0.007，无明显刹车")
    if explained_variance is not None:
        lvl = "ok" if explained_variance >= 0.70 else ("warn" if explained_variance >= 0.45 else "bad")
        add("价值拟合 EV", f"{explained_variance:.3f}", lvl, "Critic 解释方差，≥0.70 表示局势评估精准")
    if distil and distil.get("enabled"):
        d_kl = distil.get("kl")
        d_ag = distil.get("agree")
        d_roles = distil.get("roles_zh") or []
        d_title = f"定向蒸馏 ({'/'.join(d_roles)})" if (d_roles and len(d_roles) < len(ALL_ROLES)) else "单人教师蒸馏"
        if d_kl is not None:
            lvl = "ok" if (d_kl <= 0.35 and (distil.get("lr_scale") or 1.0) >= 0.5) else ("warn" if d_kl <= 0.65 else "bad")
            ag_txt = f" · 一致 {d_ag * 100:.0f}%" if d_ag is not None else ""
            add(d_title, f"KL {d_kl:.3f}{ag_txt}", lvl,
                f"solo_only={distil.get('solo_only')} · step_kl={distil.get('step_kl', '--')} · lr_scale={distil.get('lr_scale', '--')}")
    if staleness is not None:
        lvl = "ok" if staleness <= 3.5 else ("warn" if staleness <= 5.0 else "bad")
        add("策略陈旧度", f"{staleness:.2f} 步", lvl, "采样策略落后学习器的平均更新数")
    if rloo_enabled and rloo_rate is not None:
        lvl = "ok" if rloo_rate >= 0.45 else ("warn" if rloo_rate >= 0.15 else "bad")
        add("RLOO 兄弟命中", f"{rloo_rate * 100:.0f}%", lvl, "近 30 次更新触发兄弟分叉降方差的比例")
    if mem_avail_gb is not None:
        lvl = "ok" if mem_avail_gb >= 3.0 else ("warn" if mem_avail_gb >= 1.8 else "bad")
        eff_swap = trainer_swap_gb if isinstance(trainer_swap_gb, (int, float)) else swap_used_gb
        if isinstance(trainer_swap_gb, (int, float)):
            sys_txt = f" / 系统 {swap_used_gb:.1f}GB" if isinstance(swap_used_gb, (int, float)) else ""
            swap_txt = f" · 训练Swap {trainer_swap_gb:.1f}GB"
            hint_txt = f"安全线 ≥3.0 GB 且训练 Swap <1.0 GB（含其它闲置进程{sys_txt}）"
        else:
            swap_txt = f" · Swap {swap_used_gb:.1f}GB" if isinstance(swap_used_gb, (int, float)) else ""
            hint_txt = "安全线 ≥3.0 GB 且 Swap <1.5 GB"
        if isinstance(eff_swap, (int, float)) and eff_swap >= 2.0:
            lvl = "bad"
        elif isinstance(eff_swap, (int, float)) and eff_swap >= 1.0 and lvl == "ok":
            lvl = "warn"
        add("系统可用内存", f"{mem_avail_gb:.1f} GB{swap_txt}", lvl, hint_txt)
    if macro_2p and macro_2p.get("macro_wr") is not None:
        f_txt = f" · 愚者 {macro_2p['fool_wr'] * 100:.1f}%" if macro_2p.get("fool_wr") is not None else ""
        nf_txt = f" · 非愚者 {macro_2p['nofool_wr'] * 100:.1f}%" if macro_2p.get("nofool_wr") is not None else ""
        add("2P 阵容均衡胜率", f"{macro_2p['macro_wr'] * 100:.1f}%", "ok",
            f"21 阵容等权宏平均（消除难局加权偏移）{f_txt}{nf_txt}")
    if config_drift:
        add("配置漂移提示", f"{len(config_drift)} 项未同步", "warn",
            f"runtime_overrides 与 preset 不一致: {', '.join(config_drift[:4])}")
    return lights


def build_dashboard_snapshot(
    run_dir: Path,
    *,
    run_root: Path | None = None,
    ep_window: int = 1200,
    party_filter: str = "all",
    now: float | None = None,
) -> dict[str, Any]:
    """Assemble a complete JSON snapshot for a 2P / 3P / 4P / mixed SpireNet co-op run."""
    t_now = time.time() if now is None else float(now)
    root = run_root or run_dir.parent
    run_name = run_dir.name

    state = _read_json(run_dir / "autopilot_state.json")
    cfg = _read_json(run_dir / "coop_train_config.json") or _read_json(run_dir / "config.json")
    sampling = _read_json(run_dir / "sampling.active.json") or _read_json(run_dir / "sampling.json")
    goal = _read_json(run_dir / "GOAL_ACHIEVED.json")
    proc = _detect_run_processes(run_name)

    # Read bounded tails so response stays fast even on multi-GB logs
    metric_rows = _read_jsonl_tail(run_dir / "metrics.jsonl", max_bytes=3_000_000)
    ep_rows = _read_jsonl_tail(run_dir / "episodes.jsonl", max_bytes=6_000_000)
    eval_rows = _read_jsonl_all(run_dir / "autopilot_eval.jsonl")

    # Separate metrics by kind
    learners = [r for r in metric_rows if r.get("kind") == "learner"]
    trains = [r for r in metric_rows if r.get("kind") == "train" and r.get("decisions_per_s") is not None]
    starts = [r for r in metric_rows if r.get("kind") == "event" and r.get("what") == "start"]
    last_start_t = float(starts[-1]["t"]) if starts else 0.0
    last_learner_t = float(learners[-1]["t"]) if learners else 0.0

    # Determine phase & pause/resume control state
    pause_file = run_dir / "PAUSED"
    is_paused = pause_file.is_file()
    if goal:
        phase, phase_zh, phase_detail = "achieved", "已达标", "已通过盲测与新种子确认评估"
    elif proc["eval_pids"]:
        extra_p = "（已预约盲测结束后保持暂停）" if is_paused else ""
        phase, phase_zh, phase_detail = "evaluating", "盲测评估中", f"独立子进程正在跑固定面板贪心盲测{extra_p}"
    elif is_paused:
        if proc["trainer_pids"]:
            phase, phase_zh, phase_detail = "pausing", "正在保存并暂停", f"已发送 SIGINT 至 PID {proc['trainer_pids'][0]}，正在落盘 latest.pt 并释放 GPU/宿主"
        else:
            p_meta = _read_json(pause_file)
            p_ts = p_meta.get("paused_at") or state.get("paused_at") or ""
            p_note = f"于 {p_ts} 暂停 · " if p_ts else ""
            phase, phase_zh, phase_detail = "paused", "已暂停训练", f"{p_note}权重已安全保存，GPU 与宿主已释放，点击「恢复训练」可无损续训"
    elif proc["trainer_pids"]:
        if last_start_t > last_learner_t and (t_now - last_start_t) >= 5.0:
            mins = (t_now - last_start_t) / 60.0
            phase = "compiling"
            phase_zh = "冷编译 / 图捕获预热中"
            phase_detail = f"已等待 {mins:.1f} 分钟（新增控制模块首次启动约需 20-30 分钟）"
        elif learners and (t_now - last_learner_t) <= 180.0:
            phase, phase_zh, phase_detail = "training", "全速训练中", f"PID {proc['trainer_pids'][0]} 稳态推进中"
        else:
            mins = max(0.0, (t_now - max(last_learner_t, last_start_t)) / 60.0)
            phase, phase_zh, phase_detail = "warming", "预热 / 等待首批样本", f"距上次更新 {mins:.1f} 分钟"
    elif proc["autopilot_pids"]:
        phase, phase_zh, phase_detail = "autopilot_idle", "监督器待命 / 重启中", "Autopilot 正在检查并拉起训练器"
    else:
        phase, phase_zh, phase_detail = "stopped", "未运行", "历史运行存档（点击「恢复训练」可从 latest.pt 续训）"

    # Active model info
    m_cfg = cfg.get("model") or {}
    enabled_ctrl = sorted(
        k for k in (
            "coop_control_v1", "coop_control_v2",
            "necro_control_v1", "necro_control_v2",
            "silent_control_v1", "silent_control_v2",
            "regent_control_v1", "orb_control_v1", "defect_detail_v1",
            "ironclad_control_v1", "ironclad_control_v2", "fool_control_v1",
        )
        if m_cfg.get(k) is True
    )
    hc_cfg = cfg.get("hard_case") or {}
    rloo_enabled = float(hc_cfg.get("rloo_alpha", 0.0) or 0.0) > 0.0

    # Filter normal completed A10 episodes for fair stats
    normal_a10_all = [
        e for e in ep_rows
        if e.get("ep_source") in (None, "normal")
        and int(e.get("ascension", 10)) == 10
        and e.get("result") in ("win", "loss")
    ]
    normal_window = normal_a10_all[-max(50, int(ep_window)):]

    party_counts_all = collections.Counter(_party_size(str(e.get("lineup", ""))) for e in normal_window)
    party_mode = _infer_party_mode(state, sampling, proc, dict(party_counts_all))

    # Sampling weights lookup (needed for per-party target vs actual comparison too)
    samp_weights: dict[str, float] = {str(lu): float(w) for lu, w in (sampling.get("lineups") or [])}
    a8_bridges: dict[str, Any] = {str(lu): asc for lu, asc in (sampling.get("lineup_ascensions") or [])}
    target_weight_by_party: dict[int, float] = collections.defaultdict(float)
    for lu, w in samp_weights.items():
        target_weight_by_party[_party_size(lu)] += w

    # Per-party breakdown (1p / 2p / 3p / 4p) over normal_window — includes actual decision-step share
    by_party: dict[str, dict[str, Any]] = {}
    win_total_n = max(1, len(normal_window))
    win_total_dec = sum(int(e.get("decisions", 0) or 0) for e in normal_window)
    for ps in (1, 2, 3, 4):
        sub = [e for e in normal_window if _party_size(str(e.get("lineup", ""))) == ps]
        if sub:
            w = sum(1 for e in sub if e.get("result") == "win")
            lo, hi = wilson_ci(w, len(sub))
            sub_dec = sum(int(e.get("decisions", 0) or 0) for e in sub)
            by_party[f"{ps}p"] = {
                "games": len(sub),
                "wins": w,
                "win_rate": round(w / len(sub), 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in sub), 2),
                "target_weight": round(target_weight_by_party.get(ps, 0.0), 4),
                "actual_share": round(len(sub) / win_total_n, 4),
                "decision_share": round(sub_dec / win_total_dec, 4) if win_total_dec > 0 else round(len(sub) / win_total_n, 4),
                "avg_decisions": round(sub_dec / len(sub), 1) if sub_dec > 0 else 0.0,
            }

    # Apply optional party_filter ("all" | "1p" | "2p" | "3p" | "4p")
    pf_int = {"1p": 1, "2p": 2, "3p": 3, "4p": 4}.get(party_filter, 0)
    filtered_eps = [e for e in normal_window if (pf_int == 0 or _party_size(str(e.get("lineup", ""))) == pf_int)]

    # 6-role overall win rate (works uniformly for 2P, 3P, 4P, and mixed!)
    role_stats: list[dict[str, Any]] = []
    for role in ALL_ROLES:
        sub = [e for e in filtered_eps if role in str(e.get("lineup", "")).split("+")]
        n_r = len(sub)
        w_r = sum(1 for e in sub if e.get("result") == "win")
        lo_r, hi_r = wilson_ci(w_r, n_r)
        role_stats.append(
            {
                "role": role,
                "zh": ROLE_ZH.get(role, role),
                "short_zh": ROLE_SHORT_ZH.get(role, role),
                "games": n_r,
                "wins": w_r,
                "win_rate": round(w_r / n_r, 4) if n_r else None,
                "ci95": [round(lo_r, 4), round(hi_r, 4)],
                "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in sub), 2) if n_r else 0.0,
            }
        )

    # 6x6 heatmap matrix for 2P pairs (populated whenever 2P episodes exist)
    eps_2p = [e for e in normal_window if _party_size(str(e.get("lineup", ""))) == 2]
    pair_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in eps_2p:
        parts = sorted(str(e.get("lineup", "")).split("+"))
        if len(parts) == 2:
            pair_buckets["+".join(parts)].append(e)
    heatmap_2p: list[list[dict[str, Any]]] = []
    if eps_2p:
        for r_i in ALL_ROLES:
            row_cells: list[dict[str, Any]] = []
            for r_j in ALL_ROLES:
                key = "+".join(sorted((r_i, r_j)))
                arr = pair_buckets.get(key, [])
                n_p = len(arr)
                w_p = sum(1 for e in arr if e.get("result") == "win")
                row_cells.append(
                    {
                        "lineup": key,
                        "r1": r_i,
                        "r2": r_j,
                        "games": n_p,
                        "wins": w_p,
                        "win_rate": round(w_p / n_p, 4) if n_p else None,
                        "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in arr), 1) if n_p else None,
                        "weight": round(samp_weights.get(key, 0.0), 4),
                        "a8_bridge": key in a8_bridges,
                    }
                )
            heatmap_2p.append(row_cells)

    # Universal per-lineup leaderboard (essential for 3P / 4P / mixed, also useful for 2P)
    lu_buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in filtered_eps:
        lu = str(e.get("lineup", ""))
        if lu:
            lu_buckets[lu].append(e)
    lineup_rows: list[dict[str, Any]] = []
    for lu, arr in lu_buckets.items():
        n_l = len(arr)
        w_l = sum(1 for e in arr if e.get("result") == "win")
        ps = _party_size(lu)
        zh_lu = "+".join(ROLE_SHORT_ZH.get(x, x) for x in lu.split("+"))
        lineup_rows.append(
            {
                "lineup": lu,
                "zh": zh_lu,
                "party": f"{ps}P",
                "games": n_l,
                "wins": w_l,
                "win_rate": round(w_l / n_l, 4),
                "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in arr), 1),
                "weight": round(samp_weights.get(lu, 0.0), 4),
                "a8_bridge": lu in a8_bridges,
            }
        )
    lineup_rows.sort(key=lambda x: (x["win_rate"], x["mean_floor"]))

    # Survival funnel + top killer enemies
    funnel = _compute_survival_funnel(filtered_eps)
    losses = [e for e in filtered_eps if e.get("result") != "win"]
    killer_ctr: collections.Counter[str] = collections.Counter()
    killer_floor_sum: dict[str, list[int]] = collections.defaultdict(list)
    for e in losses:
        ens = e.get("enemies") or []
        if ens:
            key = " + ".join(sorted(str(x) for x in ens))
            killer_ctr[key] += 1
            killer_floor_sum[key].append(int(e.get("floor", 0)))
    top_killers = [
        {
            "name": name,
            "kills": cnt,
            "share": round(cnt / max(1, len(losses)), 4),
            "avg_floor": round(statistics.mean(killer_floor_sum[name]), 1),
        }
        for name, cnt in killer_ctr.most_common(10)
    ]

    # Source breakdown across recent episodes (normal vs hard_fork vs rare_fork vs hard_seed)
    recent_any = [e for e in ep_rows[-max(100, int(ep_window)):] if e.get("result") in ("win", "loss")]
    by_source: list[dict[str, Any]] = []
    for src in ("normal", "hard_fork", "rare_fork", "hard_seed"):
        sub = [e for e in recent_any if (e.get("ep_source") or "normal") == src]
        if sub:
            w = sum(1 for e in sub if e.get("result") == "win")
            by_source.append(
                {
                    "source": src,
                    "zh": SOURCE_ZH.get(src, src),
                    "games": len(sub),
                    "wins": w,
                    "win_rate": round(w / len(sub), 4),
                    "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in sub), 1),
                }
            )

    # Learner & throughput telemetry (steady-state tail)
    latest_updates = int(learners[-1]["updates"]) if learners else int(state.get("latest_updates", 0))
    latest_samples = int(learners[-1]["samples_seen"]) if learners else int(state.get("latest_samples", 0))
    recent_l = learners[-30:]
    dts = [
        recent_l[i]["t"] - recent_l[i - 1]["t"]
        for i in range(1, len(recent_l))
        if 0.5 < (recent_l[i]["t"] - recent_l[i - 1]["t"]) < 120.0
    ]
    def _med_field(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
        return statistics.median(vals) if vals else None

    med_update_s = statistics.median(dts) if dts else None
    med_time_train = _med_field(recent_l, "time_train")
    med_wait_s = _med_field(recent_l, "wait_s")
    med_kl = _med_field(recent_l, "approx_kl")
    med_kl_scale = _med_field(recent_l, "kl_lr_scale_mean")
    med_ev = _med_field(recent_l, "explained_variance")
    med_stale = _med_field(recent_l, "staleness_mean")
    ppo_cfg = cfg.get("ppo") or {}
    cfg_epochs = max(1, int(ppo_cfg.get("epochs", 1) or 1))
    kept_s = None
    if med_update_s and recent_l:
        kept_vals = [
            float(r.get("kept", r.get("samples", 0))) * float(r.get("epochs_done", cfg_epochs) or cfg_epochs)
            for r in recent_l
        ]
        kept_s = round(statistics.median(kept_vals) / med_update_s, 1)
    gpu_busy_frac = (
        round(med_time_train / (med_time_train + med_wait_s), 3)
        if (med_time_train is not None and med_wait_s is not None and (med_time_train + med_wait_s) > 0)
        else None
    )
    rloo_rate = None
    if recent_l and rloo_enabled:
        rloo_rate = round(sum(1 for r in recent_l if float(r.get("rloo_groups", 0) or 0) > 0) / len(recent_l), 3)

    recent_t = [r for r in trains[-30:] if float(r.get("decisions_per_s") or 0) > 0]
    dps_vals = [float(r["decisions_per_s"]) for r in recent_t]
    med_dec_s = statistics.mean(dps_vals) if dps_vals else _med_field(trains[-20:], "decisions_per_s")
    peak_dec_s = (
        sorted(dps_vals)[int(len(dps_vals) * 0.9)]
        if len(dps_vals) >= 4
        else (max(dps_vals) if dps_vals else None)
    )
    med_host_p99 = _med_field(recent_t or trains[-20:], "host_latency_ms_p99")
    med_actor_p50 = _med_field(recent_t or trains[-20:], "actor_latency_ms_p50")
    combat_nonargmax = _med_field(recent_t or trains[-20:], "combat_nonargmax")

    # Per-screen Critic explained variance breakdown (latest learner update)
    ev_by_kind_list: list[dict[str, Any]] = []
    if learners and isinstance(learners[-1].get("explained_variance_by_kind"), dict):
        raw_evk = learners[-1]["explained_variance_by_kind"]
        for k_name in ("COMBAT", "CARD_SELECT", "CARD_REWARD", "SHOP", "REST", "MAP", "EVENT", "REWARD"):
            val = raw_evk.get(k_name)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                ev_by_kind_list.append({
                    "kind": k_name,
                    "zh": KIND_ZH.get(k_name, k_name),
                    "ev": round(float(val), 3),
                })

    # Next eval ETA
    last_eval_u = int(state.get("last_eval_updates", 0))
    eval_every = int(proc["eval_every_updates"] or 240)
    next_eval_u = last_eval_u + eval_every
    rem_u = max(0, next_eval_u - latest_updates)
    eta_s = (rem_u * med_update_s) if (med_update_s and phase == "training") else None

    # LR / warmup, single/multi-teacher solo distillation, random-ban, and 3P/4P non-regression guardrails
    latest_lr = float(learners[-1]["lr"]) if (learners and isinstance(learners[-1].get("lr"), (int, float))) else (
        float(ppo_cfg["lr"]) if isinstance(ppo_cfg.get("lr"), (int, float)) else None
    )
    base_lr = float(ppo_cfg["lr"]) if isinstance(ppo_cfg.get("lr"), (int, float)) else latest_lr
    warmup_updates = int(ppo_cfg.get("warmup_updates", 0) or 0)

    distil_roles_raw = ppo_cfg.get("seat_distil_roles") or []
    distil_roles = [str(r).upper() for r in distil_roles_raw if str(r).upper() in ALL_ROLES]
    distil_rows = [
        (int(r.get("updates", 0)), r["seat_distil"])
        for r in learners
        if isinstance(r.get("seat_distil"), dict) and int(r["seat_distil"].get("rows", 0) or 0) > 0
    ]
    distil_enabled = bool(ppo_cfg.get("seat_distil_dir") and float(ppo_cfg.get("seat_distil_coef", 0.0) or 0.0) > 0.0) or bool(distil_rows)
    distil_info: dict[str, Any] = {
        "enabled": distil_enabled,
        "solo_only": bool(ppo_cfg.get("seat_distil_solo_only", False)),
        "roles": distil_roles,
        "roles_zh": [ROLE_ZH.get(r, r) for r in distil_roles],
        "coef": float(ppo_cfg.get("seat_distil_coef", 0.0) or 0.0),
        "v_coef": float(ppo_cfg.get("seat_distil_v_coef", 0.0) or 0.0),
        "every": int(ppo_cfg.get("seat_distil_every", 0) or 0),
        "target_rows": int(ppo_cfg.get("seat_distil_rows", 0) or 0),
        "series": [],
        "by_character": [],
    }
    if distil_rows:
        last_u, last_sd = distil_rows[-1]
        # Aggregate per-character KL over last 8 distillation steps so active roles appear smoothly
        char_kls: dict[str, list[float]] = collections.defaultdict(list)
        for _, sd in distil_rows[-8:]:
            for ch, val in (sd.get("kl_by_character") or {}).items():
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    char_kls[str(ch)].append(float(val))
        shown_roles = distil_roles if distil_roles else list(ALL_ROLES)
        distil_info.update(
            {
                "last_update": last_u,
                "solo_only": bool(last_sd.get("solo_only", distil_info["solo_only"])),
                "rows": int(last_sd.get("rows", 0)),
                "kl": round(float(last_sd["kl"]), 4) if isinstance(last_sd.get("kl"), (int, float)) else None,
                "v_mse": round(float(last_sd["v_mse"]), 4) if isinstance(last_sd.get("v_mse"), (int, float)) else None,
                "agree": round(float(last_sd["agree"]), 4) if isinstance(last_sd.get("agree"), (int, float)) else None,
                "lr_scale": round(float(last_sd["lr_scale"]), 3) if isinstance(last_sd.get("lr_scale"), (int, float)) else None,
                "step_kl": round(float(last_sd["step_kl"]), 5) if isinstance(last_sd.get("step_kl"), (int, float)) else None,
                "ms": round(float(last_sd["ms"]), 0) if isinstance(last_sd.get("ms"), (int, float)) else None,
                "by_character": [
                    {
                        "role": role,
                        "zh": ROLE_ZH.get(role, role),
                        "short_zh": ROLE_SHORT_ZH.get(role, role),
                        "kl": round(statistics.mean(char_kls[role]), 4) if char_kls.get(role) else None,
                    }
                    for role in shown_roles
                ],
                "series": [
                    {
                        "u": u,
                        "kl": round(float(sd.get("kl", 0.0)), 4),
                        "v_mse": round(float(sd.get("v_mse", 0.0)), 4) if isinstance(sd.get("v_mse"), (int, float)) else None,
                        "agree": round(float(sd.get("agree", 0.0)), 4),
                    }
                    for u, sd in distil_rows[-40:]
                ],
            }
        )

    rb_totals: dict[str, Any] = {}
    for tr in reversed(trains):
        rb = tr.get("random_ban")
        if isinstance(rb, dict) and isinstance(rb.get("totals"), dict):
            rb_totals = rb["totals"]
            break
    random_ban_info: dict[str, Any] = {
        "enabled": bool(cfg.get("random_ban")) or bool(rb_totals),
        "p_episode": float((cfg.get("random_ban") or {}).get("p_episode", 0.0) or 0.0),
        "ban_episode_share": rb_totals.get("ban_episode_share"),
        "ban_win_rate": rb_totals.get("ban_win_rate"),
        "free_win_rate": rb_totals.get("free_win_rate"),
        "ban_games": int(rb_totals.get("ban_wins", 0) or 0) + int(rb_totals.get("ban_losses", 0) or 0),
        "free_games": int(rb_totals.get("free_wins", 0) or 0) + int(rb_totals.get("free_losses", 0) or 0),
        "ban_cards_mean": rb_totals.get("ban_cards_mean"),
    }

    guardrails: dict[str, float] = {}
    prof_name = str(state.get("profile") or "")
    if prof_name in PROFILE_PRESET_MAP:
        try:
            pol_meta = resolve_preset_triad(prof_name)[2]
            if float(pol_meta.get("eval_min_3p_wr", 0.0) or 0.0) > 0:
                guardrails["min_3p_wr"] = float(pol_meta["eval_min_3p_wr"])
            if float(pol_meta.get("eval_min_4p_wr", 0.0) or 0.0) > 0:
                guardrails["min_4p_wr"] = float(pol_meta["eval_min_4p_wr"])
        except Exception:
            pass
    universal_ref: dict[str, Any] | None = None
    u_manifest = _read_json(REPO_ROOT / "schemas" / "spirenet" / "universal_release.json")
    if isinstance(u_manifest.get("eval"), dict):
        ue = u_manifest["eval"]
        universal_ref = {
            "label": "SpireNet-Universal 内置基线",
            "win_rate": ue.get("win_rate"),
            "by_party": ue.get("by_party") or {},
        }

    # Best blind eval & full eval history (rank by 2P WR when --target-2p-win-rate is active and 3P/4P stay safe)
    target_2p_wr = proc["target_2p_win_rate"]
    eval_history: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_rank: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    min_3p_g = float(guardrails.get("min_3p_wr", 0.0) or 0.0)
    min_4p_g = float(guardrails.get("min_4p_wr", 0.0) or 0.0)
    for r in eval_rows:
        w, n = int(r.get("wins", 0)), int(r.get("games", 0))
        lo, hi = wilson_ci(w, n)
        bp_e = r.get("by_party") or {}
        item = {
            "t": r.get("t"),
            "updates": int(r.get("updates", r.get("version", 0))),
            "games": n,
            "wins": w,
            "win_rate": round(float(r.get("win_rate", w / max(1, n))), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "mean_floor": round(float(r.get("mean_floor", 0.0)), 2),
            "elapsed_s": r.get("elapsed_s"),
            "by_party": bp_e,
            "early_stopped": bool(r.get("early_stopped", False)),
        }
        eval_history.append(item)
        if target_2p_wr is not None and isinstance(bp_e.get("2p"), dict) and int(bp_e["2p"].get("games", 0)) > 0:
            p3_ok = not (min_3p_g > 0 and isinstance(bp_e.get("3p"), dict) and int(bp_e["3p"].get("games", 0)) > 0 and float(bp_e["3p"].get("win_rate", 0.0)) < min_3p_g)
            p4_ok = not (min_4p_g > 0 and isinstance(bp_e.get("4p"), dict) and int(bp_e["4p"].get("games", 0)) > 0 and float(bp_e["4p"].get("win_rate", 0.0)) < min_4p_g)
            p2 = bp_e["2p"]
            p2_lo, _ = wilson_ci(int(p2.get("wins", 0)), int(p2.get("games", 0)))
            rank = (1.0 if (p3_ok and p4_ok) else 0.0, float(p2.get("win_rate", 0.0)), p2_lo)
        else:
            rank = (1.0, lo, float(item["win_rate"]))
        if rank > best_rank:
            best_rank = rank
            best_eval = item

    # Rolling training win-rate / floor series (bucketed into <= 40 smooth points)
    train_series: list[dict[str, Any]] = []
    if len(filtered_eps) >= 20:
        bucket_n = max(10, len(filtered_eps) // 36)
        for i in range(0, len(filtered_eps), bucket_n):
            chunk = filtered_eps[i : i + bucket_n]
            if len(chunk) < max(5, bucket_n // 2):
                continue
            w = sum(1 for e in chunk if e.get("result") == "win")
            train_series.append(
                {
                    "idx": i + len(chunk),
                    "t": chunk[-1].get("t", 0.0),
                    "win_rate": round(w / len(chunk), 4),
                    "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in chunk), 2),
                    "games": len(chunk),
                }
            )

    # Learner diagnostic series (<= 60 points)
    learner_series: list[dict[str, Any]] = []
    if learners:
        step = max(1, len(learners) // 60)
        for r in learners[::step][-60:]:
            sd = r.get("seat_distil") if isinstance(r.get("seat_distil"), dict) else None
            learner_series.append(
                {
                    "u": int(r.get("updates", 0)),
                    "kl": round(float(r.get("approx_kl", 0.0)), 5),
                    "ev": round(float(r.get("explained_variance", 0.0)), 3),
                    "ent": round(float(r.get("entropy_base_combat", 0.0)), 3) if isinstance(r.get("entropy_base_combat"), (int, float)) else None,
                    "lr": float(r["lr"]) if isinstance(r.get("lr"), (int, float)) else None,
                    "t_tr": round(float(r.get("time_train", 0.0)), 2),
                    "wait": round(float(r.get("wait_s", 0.0)), 2),
                    "rloo": int(r.get("rloo_groups", 0) or 0),
                    "distil_kl": round(float(sd["kl"]), 4) if (sd and isinstance(sd.get("kl"), (int, float))) else None,
                }
            )

    # Recent battle feed (latest 25 finished episodes of any source)
    recent_feed: list[dict[str, Any]] = []
    for e in reversed(recent_any[-25:]):
        lu = str(e.get("lineup", ""))
        ps = _party_size(lu)
        src = str(e.get("ep_source") or "normal")
        ens = e.get("enemies") or []
        recent_feed.append(
            {
                "ts": time.strftime("%H:%M:%S", time.localtime(float(e.get("t", t_now)))),
                "party": f"{ps}P",
                "source": src,
                "source_zh": SOURCE_ZH.get(src, src),
                "lineup_zh": "+".join(ROLE_SHORT_ZH.get(x, x) for x in lu.split("+")),
                "ascension": int(e.get("ascension", 10)),
                "win": e.get("result") == "win",
                "floor": int(e.get("floor", 0)),
                "killer": " + ".join(str(x) for x in ens[:2]) if (ens and e.get("result") != "win") else "",
                "decisions": int(e.get("decisions", 0)),
                "seconds": round(float(e.get("seconds", 0.0)), 1),
            }
        )

    mem = _mem_info_gb()
    swap_used_gb = (
        round(max(0.0, mem["SwapTotal"] - mem["SwapFree"]), 2)
        if ("SwapTotal" in mem and "SwapFree" in mem)
        else None
    )
    trainer_swap_gb = _trainer_swap_gb(proc["trainer_pids"])
    gpu = _gpu_info()
    latest_stepper = learners[-1].get("stepper") if (learners and isinstance(learners[-1].get("stepper"), dict)) else None
    latest_cuda_reserved = (
        round(float(learners[-1]["cuda_reserved_mb"]), 1)
        if (learners and isinstance(learners[-1].get("cuda_reserved_mb"), (int, float)))
        else None
    )

    # Lineup-balanced macro 2P WR (equal weight per lineup so hard-lineup sampling skew never hides gains)
    macro_2p: dict[str, Any] = {}
    if pair_buckets:
        all_lu_wrs = [sum(1 for e in arr if e.get("result") == "win") / len(arr) for arr in pair_buckets.values() if len(arr) >= 3]
        fool_wrs = [sum(1 for e in arr if e.get("result") == "win") / len(arr) for k, arr in pair_buckets.items() if "FOOL" in k and len(arr) >= 3]
        nofool_wrs = [sum(1 for e in arr if e.get("result") == "win") / len(arr) for k, arr in pair_buckets.items() if "FOOL" not in k and len(arr) >= 3]
        if all_lu_wrs:
            macro_2p = {
                "lineups": len(all_lu_wrs),
                "macro_wr": round(statistics.mean(all_lu_wrs), 4),
                "fool_wr": round(statistics.mean(fool_wrs), 4) if fool_wrs else None,
                "nofool_wr": round(statistics.mean(nofool_wrs), 4) if nofool_wrs else None,
            }

    # Detect un-synced drift between runtime_overrides.json and the active policy preset
    config_drift: list[str] = []
    ov_live = _read_json(run_dir / "runtime_overrides.json")
    if ov_live and prof_name in PROFILE_PRESET_MAP:
        try:
            pol_live = resolve_preset_triad(prof_name)[2]
            drift_map = {
                "lr": ("default_lr", 1e-7),
                "fool_mech_lr_mult": ("fool_mech_lr_mult", 0.05),
                "role_control_lr_mult": ("role_control_lr_mult", 0.05),
                "coop_control_lr_mult": ("coop_control_lr_mult", 0.05),
                "v22_shared_lr_mult": ("v22_shared_lr_mult", 0.05),
                "seat_distil_coef": ("seat_distil_coef", 0.05),
                "seat_distil_every": ("seat_distil_every", 0.5),
            }
            for ov_k, (pol_k, tol) in drift_map.items():
                if ov_k in ov_live and pol_k in pol_live:
                    if ov_k == "seat_distil_every" and float(pol_live.get("seat_distil_coef", 0.0) or 0.0) <= 0.0:
                        continue
                    try:
                        if abs(float(ov_live[ov_k]) - float(pol_live[pol_k])) > tol:
                            config_drift.append(f"{ov_k}({ov_live[ov_k]}!={pol_live[pol_k]})")
                    except (TypeError, ValueError):
                        pass
        except Exception:
            pass
    target_wr = proc["target_win_rate"]
    if target_2p_wr is not None:
        target_wr = target_2p_wr
    elif target_wr is None:
        target_wr = 0.50 if party_mode == "2p" else 0.80

    overall_n = len(filtered_eps)
    overall_w = sum(1 for e in filtered_eps if e.get("result") == "win")
    overall_lo, overall_hi = wilson_ci(overall_w, overall_n)

    return {
        "generated_at": t_now,
        "generated_ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_now)),
        "run_name": run_name,
        "party_mode": party_mode,
        "party_filter": party_filter,
        "available_parties": sorted(by_party.keys()),
        "phase": {"code": phase, "zh": phase_zh, "detail": phase_detail},
        "control": {
            "paused": is_paused,
            "pausing": bool(is_paused and proc["trainer_pids"]),
            "can_pause": bool((not goal) and (not is_paused) and (proc["trainer_pids"] or proc["autopilot_pids"] or proc["eval_pids"])),
            "can_resume": bool((not goal) and (is_paused or (not proc["trainer_pids"] and not proc["autopilot_pids"] and not proc["eval_pids"]))),
            "has_autopilot": bool(proc["autopilot_pids"]),
            "has_trainer": bool(proc["trainer_pids"]),
            "has_eval": bool(proc["eval_pids"]),
        },
        "target_win_rate": target_wr,
        "target_2p_win_rate": target_2p_wr,
        "target_metric": "2p" if target_2p_wr is not None else "overall",
        "specialist_baseline": _detect_specialist_baseline(root, run_dir, party_mode),
        "universal_baseline": universal_ref,
        "guardrails": guardrails,
        "best_eval": best_eval,
        "progress": {
            "updates": latest_updates,
            "samples_seen": latest_samples,
            "stage": state.get("stage", ""),
            "profile": state.get("profile", ""),
            "last_eval_updates": last_eval_u,
            "next_eval_updates": next_eval_u,
            "eval_every_updates": eval_every,
            "remaining_updates": rem_u,
            "eta_eval_s": round(eta_s, 0) if eta_s is not None else None,
            "eval_panel": state.get("eval_panel"),
            "control_modules_count": len(enabled_ctrl),
            "control_modules": enabled_ctrl,
            "envs": (cfg.get("hosts") or {}).get("envs_per_actor"),
            "transport": (cfg.get("hosts") or {}).get("transport"),
            "acting_weights": (cfg.get("learner") or {}).get("acting_weights"),
            "epochs": cfg_epochs,
            "micro_tokens": (cfg.get("learner") or {}).get("micro_tokens"),
            "lr": latest_lr,
            "base_lr": base_lr,
            "warmup_updates": warmup_updates,
        },
        "window_summary": {
            "games": overall_n,
            "wins": overall_w,
            "win_rate": round(overall_w / overall_n, 4) if overall_n else 0.0,
            "ci95": [round(overall_lo, 4), round(overall_hi, 4)],
            "mean_floor": round(statistics.mean(float(e.get("floor", 0)) for e in filtered_eps), 2) if overall_n else 0.0,
            "by_party": by_party,
            "by_source": by_source,
            "macro_2p": macro_2p,
        },
        "distillation": distil_info,
        "random_ban": random_ban_info,
        "config_drift": config_drift,
        "telemetry": {
            "decisions_per_s": round(med_dec_s, 1) if med_dec_s is not None else None,
            "peak_decisions_per_s": round(peak_dec_s, 1) if peak_dec_s is not None else None,
            "gpu_busy_frac": gpu_busy_frac,
            "kept_samples_per_s": kept_s,
            "epochs": cfg_epochs,
            "update_s": round(med_update_s, 2) if med_update_s is not None else None,
            "time_train": round(med_time_train, 2) if med_time_train is not None else None,
            "wait_s": round(med_wait_s, 2) if med_wait_s is not None else None,
            "host_p99_ms": round(med_host_p99, 1) if med_host_p99 is not None else None,
            "actor_p50_ms": round(med_actor_p50, 1) if med_actor_p50 is not None else None,
            "approx_kl": round(med_kl, 4) if med_kl is not None else None,
            "kl_lr_scale": round(med_kl_scale, 3) if med_kl_scale is not None else None,
            "explained_variance": round(med_ev, 3) if med_ev is not None else None,
            "ev_by_kind": ev_by_kind_list,
            "staleness": round(med_stale, 2) if med_stale is not None else None,
            "combat_nonargmax": round(combat_nonargmax, 3) if combat_nonargmax is not None else None,
            "rloo_hit_rate": rloo_rate,
            "cuda_reserved_mb": latest_cuda_reserved,
            "stepper": latest_stepper,
            "swap_used_gb": swap_used_gb,
            "trainer_swap_gb": trainer_swap_gb,
            "mem_gb": mem,
            "gpu": gpu,
        },
        "health": _health_lights(
            phase=phase,
            dec_s=med_dec_s,
            peak_dec_s=peak_dec_s,
            gpu_busy_frac=gpu_busy_frac,
            kept_s=kept_s,
            epochs=cfg_epochs,
            host_p99=med_host_p99,
            approx_kl=med_kl,
            kl_scale=med_kl_scale,
            explained_variance=med_ev,
            rloo_rate=rloo_rate,
            rloo_enabled=rloo_enabled,
            mem_avail_gb=mem.get("MemAvailable"),
            staleness=med_stale,
            gpu=gpu,
            cuda_reserved_mb=latest_cuda_reserved,
            distil=distil_info,
            lr=latest_lr,
            warmup_updates=warmup_updates,
            latest_updates=latest_updates,
            swap_used_gb=swap_used_gb,
            trainer_swap_gb=trainer_swap_gb,
            stepper=latest_stepper,
            macro_2p=macro_2p,
            config_drift=config_drift,
        ),
        "role_stats": role_stats,
        "heatmap_2p": heatmap_2p,
        "lineup_weakest": lineup_rows[:10],
        "lineup_strongest": list(reversed(lineup_rows[-10:])) if len(lineup_rows) > 10 else list(reversed(lineup_rows)),
        "funnel": funnel,
        "top_killers": top_killers,
        "eval_history": eval_history,
        "train_series": train_series,
        "learner_series": learner_series,
        "recent_feed": recent_feed,
    }


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SpireNet Co-op 实时训练作战大屏</title>
<style>
  :root {
    --bg: #080d1a; --panel: #10182b; --panel2: #16213a; --border: #223254;
    --text: #e8eef8; --muted: #8ea3c9; --accent: #56b4ff; --cyan: #38bdf8;
    --ok: #34d399; --warn: #fbbf24; --bad: #f87171; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
         background: radial-gradient(circle at top right, #111c36 0%, var(--bg) 52%); color: var(--text);
         font-size: 13px; line-height: 1.45; font-variant-numeric: tabular-nums; }
  header { position: sticky; top: 0; z-index: 20; background: rgba(8,13,26,.92); backdrop-filter: blur(10px);
           border-bottom: 1px solid var(--border); padding: 10px 18px; display: flex; flex-wrap: wrap;
           gap: 10px; align-items: center; justify-content: space-between; }
  .brand { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .badge { padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; display: inline-flex; align-items: center; gap: 6px; }
  .badge.training { background: rgba(52,211,153,.15); color: var(--ok); border: 1px solid rgba(52,211,153,.42); }
  .badge.compiling, .badge.warming, .badge.pausing { background: rgba(251,191,36,.15); color: var(--warn); border: 1px solid rgba(251,191,36,.42); }
  .badge.paused { background: rgba(167,139,250,.18); color: var(--purple); border: 1px solid rgba(167,139,250,.45); }
  .badge.evaluating { background: rgba(86,180,255,.16); color: var(--accent); border: 1px solid rgba(86,180,255,.45); }
  .badge.achieved { background: rgba(167,139,250,.22); color: var(--purple); border: 1px solid rgba(167,139,250,.5); }
  .badge.stopped, .badge.autopilot_idle { background: rgba(142,163,201,.14); color: var(--muted); border: 1px solid var(--border); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; box-shadow: 0 0 8px currentColor; }
  .badge.training .dot, .badge.evaluating .dot, .badge.pausing .dot { animation: pulse 2s infinite; }
  @keyframes pulse { 0%, 100% { opacity: 1; transform: scale(1); } 50% { opacity: .45; transform: scale(.85); } }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  select, button { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; transition: border-color .15s, background .15s; }
  button:hover, select:hover { border-color: var(--accent); }
  button:disabled { opacity: .55; cursor: not-allowed; }
  button.active { background: rgba(86,180,255,.22); border-color: var(--accent); color: #fff; }
  button.btn-danger { background: rgba(248,113,113,.16); border-color: rgba(248,113,113,.55); color: #fecaca; font-weight: 600; }
  button.btn-danger:hover:not(:disabled) { background: rgba(248,113,113,.28); border-color: var(--bad); color: #fff; }
  button.btn-resume { background: rgba(52,211,153,.18); border-color: rgba(52,211,153,.55); color: #a7f3d0; font-weight: 600; }
  button.btn-resume:hover:not(:disabled) { background: rgba(52,211,153,.30); border-color: var(--ok); color: #fff; }
  button.btn-warn { background: rgba(251,191,36,.16); border-color: rgba(251,191,36,.5); color: #fde68a; font-weight: 600; }
  .info-banner { display: none; padding: 7px 14px; background: rgba(86,180,255,.13); border-bottom: 1px solid rgba(86,180,255,.38); color: #bae6fd; font-size: 12px; text-align: center; }
  .seg-tabs { display: inline-flex; gap: 3px; background: #0b1224; border: 1px solid var(--border); border-radius: 7px; padding: 2px; }
  .seg-tabs button { border: none; background: transparent; padding: 3px 8px; font-size: 11px; color: var(--muted); border-radius: 5px; }
  .seg-tabs button.active { background: rgba(86,180,255,.22); color: #fff; }
  main { max-width: 1560px; margin: 0 auto; padding: 14px 18px 44px; display: flex; flex-direction: column; gap: 14px; }
  .grid { display: grid; gap: 14px; }
  .g-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .g-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .g-3 { grid-template-columns: 1.35fr 1fr; }
  @media (max-width: 1160px) { .g-4 { grid-template-columns: repeat(2, 1fr); } .g-2, .g-3 { grid-template-columns: 1fr; } }
  .card { background: linear-gradient(180deg, rgba(22,33,58,.62) 0%, var(--panel) 100%);
          border: 1px solid var(--border); border-radius: 11px; padding: 13px 15px;
          box-shadow: 0 4px 18px rgba(0,0,0,.22); }
  .card h3 { margin: 0 0 10px; font-size: 13px; color: var(--muted); font-weight: 600; display: flex; flex-wrap: wrap; gap: 8px; justify-content: space-between; align-items: center; }
  .kpi-val { font-size: 27px; font-weight: 800; letter-spacing: -0.6px; display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .kpi-delta { font-size: 12px; font-weight: 600; padding: 1px 7px; border-radius: 999px; background: rgba(86,180,255,.14); color: var(--accent); }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .progress-outer { margin-top: 16px; position: relative; }
  .progress-wrap { position: relative; height: 18px; background: #0a1020; border: 1px solid var(--border); border-radius: 999px; overflow: hidden; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, #3b82f6, #34d399); transition: width .4s ease; }
  .progress-mark { position: absolute; top: -2px; bottom: -2px; width: 2px; background: var(--warn); pointer-events: none; z-index: 2; }
  .progress-mark span { position: absolute; top: -16px; transform: translateX(-50%); font-size: 10px; color: var(--warn); white-space: nowrap; font-weight: 600; }
  .mini-prog { height: 6px; background: #0a1020; border: 1px solid rgba(255,255,255,.06); border-radius: 999px; overflow: hidden; margin-top: 7px; }
  .mini-prog > div { height: 100%; background: linear-gradient(90deg, #56b4ff, #a78bfa); transition: width .4s ease; }
  .health-strip { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; display: flex; align-items: center; gap: 8px; }
  .pill .d { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .pill.ok .d { background: var(--ok); box-shadow: 0 0 7px var(--ok); }
  .pill.warn .d { background: var(--warn); box-shadow: 0 0 7px var(--warn); }
  .pill.bad .d { background: var(--bad); box-shadow: 0 0 7px var(--bad); }
  .pill.warn { border-color: rgba(251,191,36,.35); }
  .pill.bad { border-color: rgba(248,113,113,.45); }
  .pill .t { font-size: 11px; color: var(--muted); }
  .pill .v { font-weight: 700; font-size: 13px; }
  .party-cards { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }
  .pcard { flex: 1; min-width: 145px; background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 11px; cursor: pointer; transition: border-color .15s, background .15s; }
  .pcard:hover { border-color: var(--accent); }
  .pcard.active { border-color: var(--accent); background: rgba(86,180,255,.13); }
  .pcard .pt { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; gap: 6px; }
  .pcard .pv { font-size: 18px; font-weight: 700; margin-top: 2px; }
  .pcard .ps { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .split-bar { display: flex; height: 9px; border-radius: 999px; overflow: hidden; background: #0a1020; margin-top: 7px; border: 1px solid rgba(255,255,255,.06); }
  .mini-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-bottom: 10px; }
  .mini-stat { background: var(--panel2); border: 1px solid var(--border); border-radius: 7px; padding: 7px 9px; }
  .mini-stat .mt { font-size: 11px; color: var(--muted); }
  .mini-stat .mv { font-size: 16px; font-weight: 700; margin-top: 2px; }
  .ev-chips { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; margin-top: 10px; padding-top: 9px; border-top: 1px solid rgba(34,50,84,.7); }
  @media (max-width: 720px) { .ev-chips { grid-template-columns: repeat(2, 1fr); } }
  .ev-chip { background: rgba(11,18,36,.75); border: 1px solid rgba(34,50,84,.85); border-radius: 6px; padding: 5px 8px; }
  .ev-chip .et { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  .ev-chip .eb { height: 4px; background: #0a1020; border-radius: 99px; overflow: hidden; margin-top: 4px; }
  .ev-chip .eb > div { height: 100%; border-radius: 99px; }
  .hm { width: 100%; border-collapse: separate; border-spacing: 4px; table-layout: fixed; }
  .hm th { font-size: 12px; color: var(--muted); font-weight: 600; padding: 4px 2px; text-align: center; }
  .hm th.fool-h { color: var(--warn); }
  .hm td { border-radius: 6px; text-align: center; padding: 7px 3px; font-weight: 700; font-size: 12px; border: 1px solid rgba(255,255,255,.06); }
  .hm td.fool-cell { border-color: rgba(251,191,36,.32); }
  .hm td .s { display: block; font-size: 10px; font-weight: 400; opacity: .85; margin-top: 1px; }
  .bar-row { display: grid; grid-template-columns: 130px 1fr 84px; gap: 8px; align-items: center; margin-bottom: 7px; font-size: 12px; }
  .bar-track { height: 16px; background: #0a1020; border-radius: 5px; overflow: hidden; border: 1px solid rgba(255,255,255,.05); }
  .bar-fill { height: 100%; border-radius: 4px; transition: width .3s; }
  .tbl { width: 100%; border-collapse: collapse; font-size: 12px; }
  .tbl th, .tbl td { padding: 5px 6px; border-bottom: 1px solid rgba(34,50,84,.6); text-align: left; }
  .tbl th { color: var(--muted); font-weight: 600; font-size: 11px; }
  .tbl tr.hl-best { background: rgba(52,211,153,.09); }
  .tag { display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .tag.win { background: rgba(52,211,153,.18); color: var(--ok); }
  .tag.loss { background: rgba(248,113,113,.16); color: var(--bad); }
  .tag.p1 { background: rgba(251,191,36,.18); color: var(--warn); }
  .tag.p2 { background: rgba(86,180,255,.16); color: var(--accent); }
  .tag.p3 { background: rgba(167,139,250,.18); color: var(--purple); }
  .tag.p4 { background: rgba(52,211,153,.18); color: var(--ok); }
  .tag.src { background: rgba(142,163,201,.15); color: var(--muted); }
  .tag.a8 { background: rgba(251,191,36,.2); color: var(--warn); }
  svg { width: 100%; display: block; }
  .muted { color: var(--muted); }
  .scroll { max-height: 360px; overflow-y: auto; }
  .err-banner { display: none; padding: 7px 14px; background: rgba(248,113,113,.14); border-bottom: 1px solid rgba(248,113,113,.4); color: var(--bad); font-size: 12px; text-align: center; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>🗼 SpireNet 多人合作训练作战大屏</span>
    <span id="phaseBadge" class="badge stopped"><span class="dot"></span><span id="phaseText">加载中</span></span>
    <span id="phaseDetail" class="muted" style="font-size:12px"></span>
  </div>
  <div class="controls">
    <label class="muted">运行:</label>
    <select id="runSelect"></select>
    <label class="muted">人数:</label>
    <div id="partyBtns" style="display:flex;gap:4px">
      <button data-p="all" class="active">全部</button>
      <button data-p="1p">1P</button>
      <button data-p="2p">2P</button>
      <button data-p="3p">3P</button>
      <button data-p="4p">4P</button>
    </div>
    <label class="muted">近窗:</label>
    <select id="winSelect">
      <option value="400">近 400 局</option>
      <option value="1200" selected>近 1200 局</option>
      <option value="3000">近 3000 局</option>
    </select>
    <button id="trainCtrlBtn" class="btn-danger" style="display:none" title="优雅保存 latest.pt 并暂停/恢复训练进程">⏹ 暂停训练</button>
    <button id="refreshBtn" title="立即重新拉取运行列表与最新日志">↻ 刷新</button>
    <button id="pauseBtn" title="仅暂停页面自动轮询，不影响训练进程">⏸ 暂停刷新</button>
    <span id="clockTxt" class="muted" style="font-size:11px"></span>
  </div>
</header>
<div id="infoBanner" class="info-banner"></div>
<div id="errBanner" class="err-banner"></div>

<main>
  <div class="grid g-4">
    <div class="card">
      <h3><span id="bestCardTitle">最佳盲测胜率</span> <span id="evalPanelTag" class="muted"></span></h3>
      <div class="kpi-val"><span id="kpiBestWr">--</span><span id="kpiBestGap" class="kpi-delta" style="display:none"></span></div>
      <div class="kpi-sub" id="kpiBestSub">等待数据...</div>
      <div class="kpi-sub" id="kpiBestGuard"></div>
      <div class="progress-outer">
        <div id="baseMark" class="progress-mark" style="display:none"><span id="baseMarkTxt"></span></div>
        <div class="progress-wrap"><div id="progBar" class="progress-bar" style="width:0%"></div></div>
      </div>
      <div class="kpi-sub" id="progCaption" style="display:flex;justify-content:space-between;margin-top:4px"></div>
    </div>
    <div class="card">
      <h3>近窗普通 A10 采样胜率 <span id="winFilterTag" class="muted"></span></h3>
      <div class="kpi-val" id="kpiTrainWr">--</div>
      <div class="kpi-sub" id="kpiTrainSub">--</div>
      <div class="kpi-sub" id="kpiMacro2p" style="color:var(--cyan)"></div>
      <div class="kpi-sub" id="kpiRandBan"></div>
    </div>
    <div class="card">
      <h3>训练进度与下次盲测 <span id="modeTag" class="muted"></span></h3>
      <div class="kpi-val" id="kpiUpdates">--</div>
      <div class="kpi-sub" id="kpiSamples">--</div>
      <div class="kpi-sub" id="kpiEta" style="color:var(--accent)">--</div>
      <div class="mini-prog" title="距下次盲测步数进度"><div id="evalStepBar" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h3>有效训练速率与耗时结构 <span id="hostTag" class="muted"></span></h3>
      <div class="kpi-val" id="kpiSpeed">--</div>
      <div class="kpi-sub" id="kpiCtrl">--</div>
      <div class="kpi-sub" id="kpiRuntime">--</div>
      <div id="timeSplitBar" class="split-bar" title="GPU 反传 vs 等待采样耗时占比"></div>
    </div>
  </div>

  <div class="card">
    <h3>红绿灯健康体检 <span class="muted">绿=健康 · 黄=需关注 · 红=瓶颈（悬停查看阈值与明细）</span></h3>
    <div id="healthStrip" class="health-strip"></div>
  </div>

  <div class="grid g-2">
    <div class="card">
      <h3>盲测里程碑胜率曲线（含分人数 & 95% CI）<span id="evalCountTag" class="muted"></span></h3>
      <div id="evalChart"></div>
      <div id="evalRecentTbl" style="margin-top:10px"></div>
    </div>
    <div class="card">
      <h3>近窗训练胜率 & 均层走势 <span class="muted">普通 A10 对局（自动适配 0–100%）</span></h3>
      <div id="trainChart"></div>
    </div>
  </div>

  <div class="grid g-2">
    <div class="card">
      <h3>
        <span>Learner 诊断</span>
        <span style="display:flex;align-items:center;gap:8px">
          <span id="learnerDiagTag" class="muted"></span>
          <span id="learnerTabs" class="seg-tabs">
            <button data-tab="klev" class="active">KL &amp; EV</button>
            <button data-tab="time">耗时拆解</button>
            <button data-tab="ent">熵 &amp; RLOO</button>
          </span>
        </span>
      </h3>
      <div id="learnerChart"></div>
      <div id="evKindBox"></div>
    </div>
    <div class="card">
      <h3><span id="distilTitle">教师单人蒸馏 &amp; 泛化</span> <span id="distilTag" class="muted"></span></h3>
      <div id="distilBox"></div>
    </div>
  </div>

  <div class="grid g-3">
    <div class="card">
      <h3 id="matrixTitle">阵容胜率分析 <span class="muted">点击人数卡片可快速筛选 · 黄框标出愚者组合 · 含目标配比 vs 实际步数占比</span></h3>
      <div id="partyCards" class="party-cards"></div>
      <div id="heatmapBox"></div>
      <div id="lineupTables" class="grid g-2" style="margin-top:12px"></div>
    </div>
    <div class="card">
      <h3>6 角色综合胜率（全人数通用）<span class="muted">参与该角色的普通 A10 局</span></h3>
      <div id="roleBars"></div>
      <h3 style="margin-top:16px">各训练样本来源构成</h3>
      <div id="sourceTbl"></div>
    </div>
  </div>

  <div class="grid g-2">
    <div class="card">
      <h3>爬塔生存漏斗（一眼看懂死在哪一幕）<span class="muted">从 1 层到通关</span></h3>
      <div id="funnelBox"></div>
    </div>
    <div class="card">
      <h3>头号杀手 Boss / 敌人排行榜 <span class="muted">按近窗败局击杀数排序</span></h3>
      <div id="killerBox"></div>
    </div>
  </div>

  <div class="card">
    <h3>
      <span>实时战报滚动流（最近 25 局完结对局）</span>
      <span id="feedTabs" class="seg-tabs">
        <button data-src="all" class="active">全部</button>
        <button data-src="normal">普通</button>
        <button data-src="hard_fork">难局分叉</button>
        <button data-src="rare_fork">稀有胜局</button>
        <button data-src="hard_seed">败种重放</button>
      </span>
    </h3>
    <div class="scroll" id="feedBox"></div>
  </div>
</main>

<script>
let currentRun = new URLSearchParams(location.search).get('run') || '';
let partyFilter = 'all';
let learnerTab = 'klev';
let feedSrcFilter = 'all';
let lastData = null;
let paused = false;
let timer = null;

const $ = id => document.getElementById(id);
const pct = v => (v == null ? '--' : (v * 100).toFixed(1) + '%');
const fmtNum = n => (n == null ? '--' : Number(n).toLocaleString('zh-CN'));
const fmtEta = s => {
  if (s == null) return '等待稳态测速后估算';
  if (s <= 0) return '即将触发盲测';
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h > 0 ? `约 ${h} 小时 ${m} 分钟后` : `约 ${m} 分钟后`;
};

function heatColor(wr) {
  if (wr == null) return 'rgba(30,41,59,0.5)';
  const clamped = Math.max(0.15, Math.min(0.85, wr));
  const t = (clamped - 0.15) / (0.85 - 0.15);
  const r = Math.round(215 - 165 * t);
  const g = Math.round(58 + 145 * t);
  const b = Math.round(68 + 60 * t);
  return `rgba(${r},${g},${b},0.38)`;
}

function partyTagClass(p) {
  if (p === '1P') return 'p1';
  if (p === '2P') return 'p2';
  if (p === '3P') return 'p3';
  return 'p4';
}

function renderEvalChart(hist, targetWr, baseline, universalBase, is2pTarget) {
  if (!hist || !hist.length) {
    let hint = '暂无盲测记录（首个盲测点完成后自动绘制）';
    if (universalBase && universalBase.by_party) {
      const bp = universalBase.by_party;
      const parts = ['2p', '3p', '4p'].filter(k => bp[k]).map(k => `${k.toUpperCase()} ${(bp[k].win_rate*100).toFixed(1)}%`);
      if (parts.length) hint += `<div style="margin-top:6px;font-size:11px">参考 · SpireNet-Universal 内置基线：${parts.join(' · ')}</div>`;
    }
    return `<div class="muted" style="padding:26px;text-align:center">${hint}</div>`;
  }
  const W = 620, H = 220, pad = {l: 42, r: 16, t: 18, b: 30};
  const xs = hist.map((d, idx) => idx);
  const xMax = Math.max(1, xs.length - 1);
  const hasMultiParty = hist.some(d => d.by_party && Object.keys(d.by_party).length > 1);
  const yMax = hasMultiParty ? 1.0 : Math.max(0.6, Math.min(1.0, Math.max(targetWr + 0.08, ...hist.map(d => Math.min(1, d.ci95[1])))));
  const sx = i => pad.l + (i / xMax) * (W - pad.l - pad.r);
  const sy = y => H - pad.b - (Math.max(0, Math.min(yMax, y)) / yMax) * (H - pad.t - pad.b);

  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let y = 0; y <= yMax + 0.001; y += 0.2) {
    const py = sy(y);
    svg += `<line x1="${pad.l}" y1="${py}" x2="${W-pad.r}" y2="${py}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
    svg += `<text x="${pad.l-6}" y="${py+4}" fill="#8fa2c9" font-size="10" text-anchor="end">${Math.round(y*100)}%</text>`;
  }
  const ty = sy(targetWr);
  svg += `<line x1="${pad.l}" y1="${ty}" x2="${W-pad.r}" y2="${ty}" stroke="#34d399" stroke-width="1.3" stroke-dasharray="6,4"/>`;
  svg += `<text x="${W-pad.r-2}" y="${ty-4}" fill="#34d399" font-size="10" text-anchor="end">${is2pTarget ? '2P ' : ''}目标 ${Math.round(targetWr*100)}%</text>`;
  if (baseline && baseline.win_rate != null) {
    const by = sy(baseline.win_rate);
    svg += `<line x1="${pad.l}" y1="${by}" x2="${W-pad.r}" y2="${by}" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="4,4"/>`;
    svg += `<text x="${pad.l+4}" y="${by-4}" fill="#fbbf24" font-size="10">6专精基线 ${(baseline.win_rate*100).toFixed(1)}%</text>`;
  } else if (universalBase && universalBase.win_rate != null && hasMultiParty) {
    const uRef = (is2pTarget && universalBase.by_party && universalBase.by_party['2p']) ? universalBase.by_party['2p'].win_rate : universalBase.win_rate;
    const by = sy(uRef);
    svg += `<line x1="${pad.l}" y1="${by}" x2="${W-pad.r}" y2="${by}" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="4,4"/>`;
    svg += `<text x="${pad.l+4}" y="${by-4}" fill="#fbbf24" font-size="10">Universal ${is2pTarget ? '2P ' : ''}基线 ${(uRef*100).toFixed(1)}%</text>`;
  }
  const upper = hist.map((d, i) => `${sx(i).toFixed(1)},${sy(d.ci95[1]).toFixed(1)}`).join(' ');
  const lower = [...hist].map((d, i) => [d, i]).reverse().map(([d, i]) => `${sx(i).toFixed(1)},${sy(d.ci95[0]).toFixed(1)}`).join(' ');
  svg += `<polygon points="${upper} ${lower}" fill="rgba(86,180,255,0.11)"/>`;
  if (hasMultiParty) {
    const pStyles = {
      '2p': {col: '#38bdf8', w: is2pTarget ? 2.4 : 1.6, dash: is2pTarget ? '' : '4,2'},
      '3p': {col: '#a78bfa', w: 1.5, dash: '4,2'},
      '4p': {col: '#34d399', w: 1.5, dash: '4,2'},
    };
    for (const [pk, st] of Object.entries(pStyles)) {
      const pPts = hist.map((d, i) => [d, i]).filter(([d]) => d.by_party && d.by_party[pk] && d.by_party[pk].games > 0)
        .map(([d, i]) => `${sx(i).toFixed(1)},${sy(d.by_party[pk].win_rate).toFixed(1)}`).join(' ');
      if (pPts) svg += `<polyline points="${pPts}" fill="none" stroke="${st.col}" stroke-width="${st.w}" ${st.dash ? `stroke-dasharray="${st.dash}"` : ''} opacity="0.95"/>`;
    }
  }
  const pts = hist.map((d, i) => `${sx(i).toFixed(1)},${sy(d.win_rate).toFixed(1)}`).join(' ');
  svg += `<polyline points="${pts}" fill="none" stroke="#56b4ff" stroke-width="${is2pTarget ? 1.8 : 2.3}" opacity="${is2pTarget ? 0.78 : 1}"/>`;
  hist.forEach((d, i) => {
    const cx = sx(i), cy = sy(d.win_rate);
    const col = d.games >= 200 ? '#34d399' : '#56b4ff';
    const r = d.games >= 400 ? 4.0 : 3.0;
    const bpTxt = d.by_party ? Object.entries(d.by_party).map(([k, v]) => `${k.toUpperCase()}:${(v.win_rate*100).toFixed(1)}%`).join(' ') : '';
    svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" stroke="#080d1a" stroke-width="1"><title>#${i+1} u=${d.updates} · ${d.wins}/${d.games} (${(d.win_rate*100).toFixed(1)}%) ${bpTxt} · 均层 ${d.mean_floor}</title></circle>`;
    if (is2pTarget && d.by_party && d.by_party['2p'] && d.by_party['2p'].games > 0) {
      svg += `<circle cx="${cx}" cy="${sy(d.by_party['2p'].win_rate)}" r="3.4" fill="#38bdf8" stroke="#080d1a" stroke-width="1"><title>#${i+1} u=${d.updates} · 2P ${(d.by_party['2p'].win_rate*100).toFixed(1)}% (${d.by_party['2p'].wins}/${d.by_party['2p'].games})</title></circle>`;
    }
  });
  const last = hist[hist.length - 1];
  const legend = hasMultiParty
    ? `<text x="${pad.l}" y="${H-8}" fill="#56b4ff" font-size="10">━综合</text><text x="${pad.l+42}" y="${H-8}" fill="#38bdf8" font-size="10">${is2pTarget ? '━2P(主)' : '╌2P'}</text><text x="${pad.l+92}" y="${H-8}" fill="#a78bfa" font-size="10">╌3P</text><text x="${pad.l+124}" y="${H-8}" fill="#34d399" font-size="10">╌4P</text>`
    : `<text x="${pad.l}" y="${H-8}" fill="#8fa2c9" font-size="10">#1 u=${hist[0].updates}</text>`;
  svg += legend;
  svg += `<text x="${W-pad.r}" y="${H-8}" fill="#8fa2c9" font-size="10" text-anchor="end">按轮次序 · 最新 u=${last.updates} (${(last.win_rate*100).toFixed(1)}%)</text>`;
  svg += `</svg>`;
  return svg;
}

function renderEvalRecentTable(hist, bestEval) {
  if (!hist || !hist.length) return '';
  const recent = hist.slice(-6).reverse();
  let h = `<table class="tbl"><thead><tr><th>轮次 / u</th><th>综合</th><th>2P</th><th>3P</th><th>4P</th><th>均层</th><th>耗时</th></tr></thead><tbody>`;
  for (const r of recent) {
    const bp = r.by_party || {};
    const isBest = bestEval && r.updates === bestEval.updates && r.win_rate === bestEval.win_rate && r.games === bestEval.games;
    const fP = k => (bp[k] && bp[k].games > 0) ? `<b>${(bp[k].win_rate*100).toFixed(1)}%</b>` : '<span class="muted">--</span>';
    const dur = r.elapsed_s ? `${Math.round(r.elapsed_s / 60)}m` : '--';
    h += `<tr class="${isBest ? 'hl-best' : ''}"><td>u=${r.updates}${isBest ? ' ⭐' : ''}</td><td><b>${(r.win_rate*100).toFixed(1)}%</b> <span class="muted">(${r.wins}/${r.games})</span></td><td>${fP('2p')}</td><td>${fP('3p')}</td><td>${fP('4p')}</td><td>${r.mean_floor}F</td><td class="muted">${dur}</td></tr>`;
  }
  h += `</tbody></table>`;
  return h;
}

function renderTrainChart(series) {
  if (!series || series.length < 2) return '<div class="muted" style="padding:28px;text-align:center">样本积累中...</div>';
  const W = 620, H = 225, pad = {l: 42, r: 42, t: 18, b: 30};
  const maxWr = Math.max(...series.map(d => d.win_rate));
  const yMax = maxWr > 0.72 ? 1.0 : 0.8;
  const sx = i => pad.l + (i / (series.length - 1)) * (W - pad.l - pad.r);
  const syW = y => H - pad.b - (Math.max(0, Math.min(yMax, y)) / yMax) * (H - pad.t - pad.b);
  const syF = f => H - pad.b - (Math.max(20, Math.min(48, f)) - 20) / 28 * (H - pad.t - pad.b);
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let y = 0; y <= yMax + 0.001; y += 0.2) {
    const py = syW(y);
    svg += `<line x1="${pad.l}" y1="${py}" x2="${W-pad.r}" y2="${py}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
    svg += `<text x="${pad.l-6}" y="${py+4}" fill="#34d399" font-size="10" text-anchor="end">${Math.round(y*100)}%</text>`;
  }
  const pWr = series.map((d, i) => `${sx(i).toFixed(1)},${syW(d.win_rate).toFixed(1)}`).join(' ');
  const pFl = series.map((d, i) => `${sx(i).toFixed(1)},${syF(d.mean_floor).toFixed(1)}`).join(' ');
  svg += `<polyline points="${pFl}" fill="none" stroke="#a78bfa" stroke-width="1.8" stroke-dasharray="4,2"/>`;
  svg += `<polyline points="${pWr}" fill="none" stroke="#34d399" stroke-width="2.2"/>`;
  for (let i = 0; i < series.length; i++) {
    const d = series[i];
    svg += `<circle cx="${sx(i).toFixed(1)}" cy="${syW(d.win_rate).toFixed(1)}" r="2.6" fill="#34d399"><title>第 ${d.idx} 局 · 胜率 ${(d.win_rate*100).toFixed(1)}% · 均层 ${d.mean_floor}F (${d.games}局桶)</title></circle>`;
  }
  svg += `<text x="${W-pad.r+5}" y="${syF(46)+4}" fill="#a78bfa" font-size="10">46F</text>`;
  svg += `<text x="${W-pad.r+5}" y="${syF(32)+4}" fill="#a78bfa" font-size="10">32F</text>`;
  svg += `<text x="${pad.l}" y="${H-8}" fill="#34d399" font-size="10">● 采样胜率 (左轴)</text>`;
  svg += `<text x="${pad.l+108}" y="${H-8}" fill="#a78bfa" font-size="10">--- 均层 (右轴)</text>`;
  svg += `<text x="${W-pad.r}" y="${H-8}" fill="#8fa2c9" font-size="10" text-anchor="end">共 ${series[series.length-1].idx} 局</text>`;
  svg += `</svg>`;
  return svg;
}

function renderLearnerChart(series, tab) {
  if (!series || series.length < 2) return '<div class="muted" style="padding:26px;text-align:center">等待 Learner 更新数据...</div>';
  const W = 620, H = 195, pad = {l: 48, r: 44, t: 16, b: 28};
  const sx = i => pad.l + (i / (series.length - 1)) * (W - pad.l - pad.r);
  const last = series[series.length - 1];
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;

  if (tab === 'time') {
    const tMax = Math.max(40, ...series.map(d => (d.t_tr || 0) + (d.wait || 0))) * 1.1;
    const sy = v => H - pad.b - (Math.max(0, Math.min(tMax, v)) / tMax) * (H - pad.t - pad.b);
    for (let i = 0; i <= 4; i++) {
      const val = tMax * (i / 4);
      const py = sy(val);
      svg += `<line x1="${pad.l}" y1="${py}" x2="${W-pad.r}" y2="${py}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-6}" y="${py+4}" fill="#8fa2c9" font-size="10" text-anchor="end">${Math.round(val)}s</text>`;
    }
    const pTr = series.map((d, i) => `${sx(i).toFixed(1)},${sy(d.t_tr || 0).toFixed(1)}`).join(' ');
    const pWt = series.map((d, i) => `${sx(i).toFixed(1)},${sy(d.wait || 0).toFixed(1)}`).join(' ');
    svg += `<polyline points="${pTr}" fill="none" stroke="#56b4ff" stroke-width="2.1"/>`;
    svg += `<polyline points="${pWt}" fill="none" stroke="#fbbf24" stroke-width="1.9" stroke-dasharray="4,2"/>`;
    svg += `<text x="${pad.l}" y="${H-8}" fill="#56b4ff" font-size="10">━ GPU 反传 (${(last.t_tr ?? 0).toFixed(1)}s)</text>`;
    svg += `<text x="${pad.l+132}" y="${H-8}" fill="#fbbf24" font-size="10">╌ 等采样 (${(last.wait ?? 0).toFixed(1)}s)</text>`;
  } else if (tab === 'ent') {
    const entMax = Math.max(1.5, ...series.map(d => d.ent || 0)) * 1.15;
    const rMax = Math.max(3, ...series.map(d => d.rloo || 0));
    const syE = v => H - pad.b - (Math.max(0, Math.min(entMax, v)) / entMax) * (H - pad.t - pad.b);
    const syR = v => H - pad.b - (Math.max(0, Math.min(rMax, v)) / rMax) * (H - pad.t - pad.b);
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const py = H - pad.b - frac * (H - pad.t - pad.b);
      svg += `<line x1="${pad.l}" y1="${py}" x2="${W-pad.r}" y2="${py}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-6}" y="${py+4}" fill="#a78bfa" font-size="10" text-anchor="end">${(entMax * frac).toFixed(2)}</text>`;
      svg += `<text x="${W-pad.r+5}" y="${py+4}" fill="#34d399" font-size="10">${Math.round(rMax * frac)}</text>`;
    }
    const pEnt = series.filter(d => d.ent != null).map((d, i, arr) => `${(pad.l + (i/Math.max(1,arr.length-1))*(W-pad.l-pad.r)).toFixed(1)},${syE(d.ent).toFixed(1)}`).join(' ');
    const pR = series.map((d, i) => `${sx(i).toFixed(1)},${syR(d.rloo || 0).toFixed(1)}`).join(' ');
    if (pEnt) svg += `<polyline points="${pEnt}" fill="none" stroke="#a78bfa" stroke-width="2.1"/>`;
    svg += `<polyline points="${pR}" fill="none" stroke="#34d399" stroke-width="1.6" stroke-dasharray="3,2"/>`;
    svg += `<text x="${pad.l}" y="${H-8}" fill="#a78bfa" font-size="10">━ 战斗基准熵 (${last.ent != null ? last.ent.toFixed(3) : '--'})</text>`;
    svg += `<text x="${pad.l+152}" y="${H-8}" fill="#34d399" font-size="10">╌ RLOO 兄弟组 (${last.rloo ?? 0})</text>`;
  } else {
    const klMax = Math.max(0.01, ...series.map(d => d.kl || 0)) * 1.15;
    const syK = k => H - pad.b - (Math.max(0, Math.min(klMax, k)) / klMax) * (H - pad.t - pad.b);
    const syE = e => H - pad.b - Math.max(0, Math.min(1, e)) * (H - pad.t - pad.b);
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const py = H - pad.b - frac * (H - pad.t - pad.b);
      svg += `<line x1="${pad.l}" y1="${py}" x2="${W-pad.r}" y2="${py}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-6}" y="${py+4}" fill="#fbbf24" font-size="10" text-anchor="end">${(klMax * frac).toFixed(4)}</text>`;
      svg += `<text x="${W-pad.r+5}" y="${py+4}" fill="#34d399" font-size="10">${frac.toFixed(2)}</text>`;
    }
    const pEv = series.map((d, i) => `${sx(i).toFixed(1)},${syE(d.ev ?? 0).toFixed(1)}`).join(' ');
    const pKl = series.map((d, i) => `${sx(i).toFixed(1)},${syK(d.kl ?? 0).toFixed(1)}`).join(' ');
    svg += `<polyline points="${pEv}" fill="none" stroke="#34d399" stroke-width="2.1"/>`;
    svg += `<polyline points="${pKl}" fill="none" stroke="#fbbf24" stroke-width="2.0"/>`;
    svg += `<text x="${pad.l}" y="${H-8}" fill="#fbbf24" font-size="10">━ approx_kl (${last.kl.toFixed(4)})</text>`;
    svg += `<text x="${pad.l+132}" y="${H-8}" fill="#34d399" font-size="10">━ 价值 EV (${(last.ev ?? 0).toFixed(3)})</text>`;
  }
  svg += `<text x="${W-pad.r}" y="${H-8}" fill="#8fa2c9" font-size="10" text-anchor="end">u=${series[0].u} → u=${last.u}</text>`;
  svg += `</svg>`;
  return svg;
}

function renderEvByKind(evList) {
  if (!evList || !evList.length) return '';
  let h = `<div class="ev-chips">`;
  for (const item of evList) {
    const v = Math.max(0, Math.min(1, item.ev));
    const col = item.ev >= 0.75 ? '#34d399' : (item.ev >= 0.55 ? '#56b4ff' : '#fbbf24');
    h += `<div class="ev-chip" title="${item.kind} Critic 解释方差 ${item.ev.toFixed(3)}">
      <div class="et"><span>${item.zh}</span><b style="color:${col}">${item.ev.toFixed(3)}</b></div>
      <div class="eb"><div style="width:${(v*100).toFixed(1)}%;background:${col}"></div></div>
    </div>`;
  }
  h += `</div>`;
  return h;
}

function renderDistilChart(series) {
  if (!series || series.length < 2) return '';
  const W = 560, H = 128, pad = {l: 40, r: 40, t: 12, b: 24};
  const klMax = Math.max(0.35, ...series.map(d => d.kl || 0)) * 1.15;
  const sx = i => pad.l + (i / (series.length - 1)) * (W - pad.l - pad.r);
  const syK = k => H - pad.b - (Math.max(0, Math.min(klMax, k)) / klMax) * (H - pad.t - pad.b);
  const syA = a => H - pad.b - Math.max(0, Math.min(1, a)) * (H - pad.t - pad.b);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="margin-top:8px">`;
  for (let i = 0; i <= 2; i++) {
    const frac = i / 2;
    const py = H - pad.b - frac * (H - pad.t - pad.b);
    svg += `<line x1="${pad.l}" y1="${py}" x2="${W-pad.r}" y2="${py}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
    svg += `<text x="${pad.l-5}" y="${py+3}" fill="#56b4ff" font-size="9" text-anchor="end">${(klMax*frac).toFixed(2)}</text>`;
    svg += `<text x="${W-pad.r+5}" y="${py+3}" fill="#34d399" font-size="9">${Math.round(frac*100)}%</text>`;
  }
  const pK = series.map((d, i) => `${sx(i).toFixed(1)},${syK(d.kl || 0).toFixed(1)}`).join(' ');
  const pA = series.map((d, i) => `${sx(i).toFixed(1)},${syA(d.agree || 0).toFixed(1)}`).join(' ');
  svg += `<polyline points="${pA}" fill="none" stroke="#34d399" stroke-width="1.8"/>`;
  svg += `<polyline points="${pK}" fill="none" stroke="#56b4ff" stroke-width="2.0"/>`;
  const last = series[series.length - 1];
  svg += `<text x="${pad.l}" y="${H-6}" fill="#56b4ff" font-size="9.5">━ 教师 KL (${last.kl.toFixed(3)})</text>`;
  svg += `<text x="${pad.l+118}" y="${H-6}" fill="#34d399" font-size="9.5">━ 一致率 (${(last.agree*100).toFixed(1)}%)</text>`;
  svg += `<text x="${W-pad.r}" y="${H-6}" fill="#8fa2c9" font-size="9.5" text-anchor="end">u=${series[0].u} → u=${last.u}</text>`;
  svg += `</svg>`;
  return svg;
}

function renderDistilPanel(distil, rb) {
  let html = '';
  if (distil && distil.enabled) {
    const rolesZh = distil.roles_zh || [];
    const scopeTxt = (rolesZh.length && rolesZh.length < 6) ? `仅 ${rolesZh.join('+')}` : '全 6 角色';
    const thirdCard = (distil.v_coef && distil.v_coef > 0)
      ? `<div class="mini-stat"><div class="mt">价值蒸馏 MSE / 倍率</div><div class="mv">${distil.v_mse != null ? distil.v_mse.toFixed(3) : '--'} <span class="muted" style="font-size:11px">×${distil.lr_scale ?? '--'}</span></div></div>`
      : `<div class="mini-stat"><div class="mt">单步 KL / 耗时</div><div class="mv">${distil.step_kl != null ? distil.step_kl.toFixed(4) : '--'} <span class="muted" style="font-size:11px">${distil.ms != null ? (distil.ms/1000).toFixed(1)+'s' : ''}</span></div></div>`;
    html += `<div class="mini-grid">
      <div class="mini-stat"><div class="mt">教师策略 KL (${scopeTxt})</div><div class="mv" style="color:var(--accent)">${distil.kl != null ? distil.kl.toFixed(3) : '--'}</div></div>
      <div class="mini-stat"><div class="mt">首选动作一致率</div><div class="mv" style="color:var(--ok)">${distil.agree != null ? (distil.agree*100).toFixed(1)+'%' : '--'}</div></div>
      ${thirdCard}
    </div>`;
    const chars = (distil.by_character || []).filter(c => c.kl != null);
    if (chars.length) {
      const maxC = Math.max(0.4, ...chars.map(c => c.kl));
      html += `<div class="muted" style="font-size:11px;margin-bottom:5px">目标角色离 v2.2 专精教师距离（近 8 次均值 KL，越低越接近专精）</div>`;
      html += chars.map(c => {
        const col = c.kl <= 0.18 ? '#34d399' : (c.kl <= 0.35 ? '#56b4ff' : '#fbbf24');
        return `<div class="bar-row" style="grid-template-columns:96px 1fr 64px"><div><b>${c.zh}</b></div>` +
               `<div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, (c.kl/maxC)*100).toFixed(1)}%;background:${col}"></div></div>` +
               `<div style="text-align:right"><b>${c.kl.toFixed(3)}</b></div></div>`;
      }).join('');
    } else {
      html += `<div class="muted" style="font-size:12px;margin-bottom:8px">已开启 ${scopeTxt}（每 ${distil.every || '--'} 步 · ${distil.target_rows || '--'} 行 · coef=${distil.coef}），等待首批蒸馏记录...</div>`;
    }
    html += renderDistilChart(distil.series);
  } else {
    html += `<div class="muted" style="font-size:12px;margin-bottom:10px">当前运行未启用教师单人蒸馏（纯多人 PPO 模式）</div>`;
  }
  if (rb && rb.enabled) {
    const share = rb.ban_episode_share != null ? (rb.ban_episode_share * 100).toFixed(1) + '%' : '--';
    html += `<div style="margin-top:10px;padding-top:9px;border-top:1px solid rgba(34,50,84,.7);display:flex;flex-wrap:wrap;gap:12px;font-size:12px">
      <span>🎲 <b>Random-Ban 禁卡泛化</b>：实测占比 <b>${share}</b> (目标 ${(rb.p_episode*100).toFixed(0)}%)</span>
      <span>禁卡局 <b>${pct(rb.ban_win_rate)}</b> <span class="muted">(${rb.ban_games}局)</span></span>
      <span>正常局 <b>${pct(rb.free_win_rate)}</b> <span class="muted">(${rb.free_games}局)</span></span>
    </div>`;
  }
  return html;
}

function renderHeatmap(hm, roles) {
  if (!hm || !hm.length) return '';
  let h = `<table class="hm"><thead><tr><th>2P 组合</th>`;
  for (const r of roles) h += `<th class="${r.role === 'FOOL' ? 'fool-h' : ''}">${r.short_zh}</th>`;
  h += `</tr></thead><tbody>`;
  hm.forEach((row, i) => {
    const isFoolRow = roles[i].role === 'FOOL';
    h += `<tr><th class="${isFoolRow ? 'fool-h' : ''}">${roles[i].short_zh}</th>`;
    row.forEach((c, j) => {
      if (j < i) {
        h += `<td style="background:rgba(15,23,42,.35);color:#475569;font-weight:400">·</td>`;
      } else {
        const bg = heatColor(c.win_rate);
        const wTxt = c.win_rate == null ? '--' : (c.win_rate * 100).toFixed(0) + '%';
        const sub = c.games ? `${c.games}局·F${c.mean_floor}` : '0局';
        const tag = c.a8_bridge ? ' 🌉' : '';
        const foolCls = (c.r1 === 'FOOL' || c.r2 === 'FOOL') ? 'fool-cell' : '';
        h += `<td class="${foolCls}" style="background:${bg}" title="${c.lineup} | 胜率 ${pct(c.win_rate)} (${c.wins}/${c.games}) | 均层 ${c.mean_floor ?? '--'} | 采样权重 ${(c.weight*100).toFixed(1)}%">${wTxt}${tag}<span class="s">${sub}</span></td>`;
      }
    });
    h += `</tr>`;
  });
  h += `</tbody></table>`;
  return h;
}

function renderLineupTable(title, rows) {
  if (!rows || !rows.length) return '';
  let h = `<div><div class="muted" style="font-size:11px;margin-bottom:5px;font-weight:600">${title}</div><table class="tbl"><thead><tr><th>阵容</th><th>人数</th><th>胜率</th><th>均层</th><th>权重</th></tr></thead><tbody>`;
  for (const r of rows) {
    const pCls = partyTagClass(r.party);
    const br = r.a8_bridge ? ' <span class="tag a8">A8桥</span>' : '';
    h += `<tr><td>${r.zh}${br}</td><td><span class="tag ${pCls}">${r.party}</span></td><td><b>${(r.win_rate*100).toFixed(1)}%</b> <span class="muted">(${r.wins}/${r.games})</span></td><td>${r.mean_floor}F</td><td>${(r.weight*100).toFixed(1)}%</td></tr>`;
  }
  h += `</tbody></table></div>`;
  return h;
}

function renderFeed(feed) {
  const rows = (feed || []).filter(e => feedSrcFilter === 'all' || e.source === feedSrcFilter);
  if (!rows.length) return '<div class="muted" style="padding:18px;text-align:center">当前筛选下暂无战报</div>';
  return `<table class="tbl"><thead><tr><th>时间</th><th>人数</th><th>来源</th><th>阵容</th><th>结果</th><th>楼层</th><th>击杀者</th><th>步数</th><th>用时</th></tr></thead><tbody>` +
    rows.map(e => {
      const pCls = partyTagClass(e.party);
      return `<tr><td class="muted">${e.ts}</td><td><span class="tag ${pCls}">${e.party}</span></td><td><span class="tag src">${e.source_zh}</span></td>` +
             `<td>${e.lineup_zh}</td><td><span class="tag ${e.win?'win':'loss'}">${e.win?'胜':'负'}</span></td>` +
             `<td>${e.floor}F</td><td class="muted">${e.killer || '--'}</td><td>${e.decisions}</td><td class="muted">${e.seconds}s</td></tr>`;
    }).join('') + `</tbody></table>`;
}

function setPartyFilter(p) {
  partyFilter = p;
  for (const b of $('partyBtns').querySelectorAll('button')) {
    b.classList.toggle('active', b.dataset.p === p);
  }
  refresh();
}

async function loadRuns() {
  const res = await fetch('/api/runs');
  const runs = await res.json();
  const sel = $('runSelect');
  const prev = currentRun;
  sel.innerHTML = '';
  for (const r of runs) {
    const opt = document.createElement('option');
    opt.value = r.name;
    const wr = r.best_eval_wr != null && r.best_eval_wr >= 0 ? ` · 最佳 ${(r.best_eval_wr*100).toFixed(1)}%` : '';
    opt.textContent = `${r.running ? '🟢 ' : '⚪ '}${r.name} [${r.party_mode.toUpperCase()}${wr}]`;
    sel.appendChild(opt);
  }
  if (!prev && runs.length) currentRun = runs[0].name;
  if (currentRun) sel.value = currentRun;
}

async function refresh() {
  if (!currentRun) return;
  const win = $('winSelect').value;
  let d;
  try {
    const res = await fetch(`/api/status?run=${encodeURIComponent(currentRun)}&window=${win}&party=${partyFilter}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    d = await res.json();
    $('errBanner').style.display = 'none';
  } catch (err) {
    const eb = $('errBanner');
    eb.textContent = `⚠ 监控数据拉取失败（${err.message}），将在 5 秒后自动重试...`;
    eb.style.display = 'block';
    return;
  }
  lastData = d;

  $('clockTxt').textContent = `刷新于 ${d.generated_ts}`;
  const pb = $('phaseBadge');
  pb.className = `badge ${d.phase.code}`;
  $('phaseText').textContent = d.phase.zh;
  $('phaseDetail').textContent = d.phase.detail;

  // Train pause/resume control button state
  const ctrl = d.control || {};
  const tbtn = $('trainCtrlBtn');
  if (ctrl.pausing) {
    tbtn.style.display = 'inline-block';
    tbtn.disabled = true;
    tbtn.className = 'btn-warn';
    tbtn.dataset.action = '';
    tbtn.textContent = '⏳ 正在保存暂停...';
  } else if (ctrl.can_pause) {
    tbtn.style.display = 'inline-block';
    tbtn.disabled = false;
    tbtn.className = 'btn-danger';
    tbtn.dataset.action = 'pause';
    tbtn.textContent = ctrl.has_eval ? '⏹ 盲测后暂停训练' : '⏹ 暂停训练';
  } else if (ctrl.can_resume) {
    tbtn.style.display = 'inline-block';
    tbtn.disabled = false;
    tbtn.className = 'btn-resume';
    tbtn.dataset.action = 'resume';
    tbtn.textContent = '▶ 恢复训练';
  } else {
    tbtn.style.display = 'none';
  }

  // Best eval KPI + progress bar aligned to target metric (2P when --target-2p-win-rate is active)
  const be = d.best_eval;
  const tgt = d.target_win_rate || 0.5;
  const is2pTarget = d.target_metric === '2p';
  const gr = d.guardrails || {};
  $('bestCardTitle').textContent = is2pTarget ? '最佳盲测 2P 胜率（主目标）' : '最佳盲测胜率';
  $('evalPanelTag').textContent = d.progress.eval_panel || d.party_mode.toUpperCase();
  if (be) {
    const bpBe = be.by_party || {};
    const has2p = is2pTarget && bpBe['2p'] && bpBe['2p'].games > 0;
    const curWr = has2p ? bpBe['2p'].win_rate : be.win_rate;
    $('kpiBestWr').textContent = `${(curWr * 100).toFixed(2)}%`;
    const gap = (tgt - curWr) * 100;
    const gapEl = $('kpiBestGap');
    gapEl.style.display = 'inline-block';
    gapEl.textContent = gap > 0 ? `距目标 -${gap.toFixed(1)}pp` : '已达标';
    gapEl.style.color = gap > 0 ? 'var(--accent)' : 'var(--ok)';
    if (has2p) {
      $('kpiBestSub').textContent = `2P ${bpBe['2p'].wins}/${bpBe['2p'].games} (均层 ${bpBe['2p'].mean_floor}F) · 综合 ${(be.win_rate*100).toFixed(1)}% (${be.wins}/${be.games}) · u=${be.updates}`;
    } else {
      $('kpiBestSub').textContent = `${be.wins}/${be.games} 局 (CI ${(be.ci95[0]*100).toFixed(1)}%-${(be.ci95[1]*100).toFixed(1)}%) · 均层 ${be.mean_floor} · u=${be.updates}`;
    }
    const bpSummary = ['2p', '3p', '4p'].filter(k => bpBe[k] && bpBe[k].games > 0)
      .map(k => {
        const gMin = k === '3p' ? gr.min_3p_wr : (k === '4p' ? gr.min_4p_wr : null);
        const okTag = gMin ? (bpBe[k].win_rate >= gMin ? '✓' : '⚠') : '';
        return `${k.toUpperCase()} ${(bpBe[k].win_rate*100).toFixed(1)}%${okTag}`;
      }).join(' · ');
    $('kpiBestGuard').innerHTML = bpSummary ? `<span style="color:var(--accent)">${bpSummary}</span>` : '';
    $('progBar').style.width = `${Math.min(100, (curWr / tgt) * 100).toFixed(1)}%`;
  } else {
    $('kpiBestWr').textContent = '--';
    $('kpiBestGap').style.display = 'none';
    $('kpiBestSub').textContent = '尚无盲测记录（首次盲测在 u=' + (d.progress.next_eval_updates || 200) + '）';
    const gTxt = [
      gr.min_3p_wr ? `3P≥${Math.round(gr.min_3p_wr*100)}%` : '',
      gr.min_4p_wr ? `4P≥${Math.round(gr.min_4p_wr*100)}%` : '',
    ].filter(Boolean).join(' · ');
    $('kpiBestGuard').innerHTML = gTxt ? `🛡️ 不退化护栏：<b>${gTxt}</b>` : '';
    $('progBar').style.width = '0%';
  }
  const refMark = d.specialist_baseline || (d.party_mode === 'mixed' && d.universal_baseline && d.universal_baseline.win_rate ? d.universal_baseline : null);
  const refWr = refMark ? ((is2pTarget && refMark.by_party && refMark.by_party['2p']) ? refMark.by_party['2p'].win_rate : refMark.win_rate) : null;
  if (refMark && refWr != null) {
    const bm = $('baseMark');
    bm.style.display = 'block';
    bm.style.left = `${Math.min(96, Math.max(4, (refWr / tgt) * 100)).toFixed(1)}%`;
    $('baseMarkTxt').textContent = `${d.specialist_baseline ? '专精' : '基线'} ${(refWr*100).toFixed(1)}%`;
  } else {
    $('baseMark').style.display = 'none';
  }
  $('progCaption').innerHTML = `<span>0%</span><span>${is2pTarget ? '2P ' : ''}目标 ${(tgt*100).toFixed(0)}%</span>`;

  // Window summary KPI + macro 2P balanced WR
  const ws = d.window_summary;
  $('winFilterTag').textContent = partyFilter === 'all' ? d.party_mode.toUpperCase() : partyFilter.toUpperCase();
  $('kpiTrainWr').textContent = pct(ws.win_rate);
  $('kpiTrainSub').textContent = `${ws.wins}/${ws.games} 局 (CI ${(ws.ci95[0]*100).toFixed(1)}%-${(ws.ci95[1]*100).toFixed(1)}%) · 均层 ${ws.mean_floor}/46`;
  const m2 = ws.macro_2p || {};
  $('kpiMacro2p').textContent = m2.macro_wr != null
    ? `2P 等权宏均 ${(m2.macro_wr*100).toFixed(1)}%（愚者 ${pct(m2.fool_wr)} · 非愚者 ${pct(m2.nofool_wr)}）` : '';
  const rb = d.random_ban || {};
  $('kpiRandBan').textContent = rb.enabled && rb.free_win_rate != null
    ? `正常局 ${(rb.free_win_rate*100).toFixed(1)}% · 禁卡局 ${pct(rb.ban_win_rate)}` : '';

  // Progress KPI + eval progress bar
  const pr = d.progress;
  $('modeTag').textContent = pr.profile || '';
  $('kpiUpdates').textContent = `u = ${fmtNum(pr.updates)}`;
  const warmTxt = (pr.warmup_updates && pr.updates < pr.warmup_updates) ? ` · 热身 ${pr.updates}/${pr.warmup_updates}` : '';
  $('kpiSamples').textContent = `累计样本 ${(pr.samples_seen / 1e6).toFixed(2)}M · 阶段 ${pr.stage || '--'}${warmTxt}`;
  $('kpiEta').textContent = `下次盲测 u=${pr.next_eval_updates}（余 ${pr.remaining_updates} 步 · ${fmtEta(pr.eta_eval_s)}）`;
  const evalSpan = Math.max(1, pr.eval_every_updates || (pr.next_eval_updates - pr.last_eval_updates) || 200);
  const evalDonePct = Math.max(0, Math.min(100, ((pr.updates - pr.last_eval_updates) / evalSpan) * 100));
  $('evalStepBar').style.width = `${evalDonePct.toFixed(1)}%`;

  // Speed & Arch KPI + train/wait split bar
  const tel = d.telemetry;
  const epBadge = pr.epochs ? `${pr.epochs}ep` : '';
  const mtBadge = pr.micro_tokens ? `${Math.round(pr.micro_tokens/1024)}k tok` : '';
  $('hostTag').textContent = [pr.envs ? `${pr.envs} envs` : '', epBadge, mtBadge].filter(Boolean).join(' · ');
  $('kpiSpeed').textContent = tel.kept_samples_per_s ? `${fmtNum(Math.round(tel.kept_samples_per_s))} 步/秒` : (tel.decisions_per_s ? `${fmtNum(Math.round(tel.decisions_per_s))} 步/秒` : '--');
  const pkTxt = tel.peak_decisions_per_s ? ` / 峰值 ${fmtNum(Math.round(tel.peak_decisions_per_s))}` : '';
  $('kpiCtrl').textContent = `净采样 ${tel.decisions_per_s ? fmtNum(Math.round(tel.decisions_per_s)) : '--'}${pkTxt} · 模块 ${pr.control_modules_count}/12 · ${pr.acting_weights || '--'}`;
  const busyTxt = tel.gpu_busy_frac != null ? ` · GPU 忙碌 ${(tel.gpu_busy_frac*100).toFixed(0)}%` : '';
  $('kpiRuntime').textContent = `每轮 ${tel.update_s ?? '--'}s（反传 ${tel.time_train ?? '--'}s / 等采样 ${tel.wait_s ?? '--'}s${busyTxt}）`;
  const trS = tel.time_train || 0, wtS = tel.wait_s || 0;
  const totS = trS + wtS;
  $('timeSplitBar').innerHTML = totS > 0
    ? `<div style="width:${(trS/totS*100).toFixed(1)}%;background:#56b4ff" title="GPU 反传 ${(trS/totS*100).toFixed(0)}%"></div>` +
      `<div style="width:${(wtS/totS*100).toFixed(1)}%;background:#fbbf24" title="等待采样 ${(wtS/totS*100).toFixed(0)}%"></div>`
    : '';

  // Health strip
  $('healthStrip').innerHTML = d.health.map(h =>
    `<div class="pill ${h.level}" title="${h.hint}"><span class="d"></span><div><div class="t">${h.title}</div><div class="v">${h.value}</div></div></div>`
  ).join('');

  // Eval chart + recent 6-round comparison table
  $('evalCountTag').textContent = `共 ${d.eval_history.length} 轮`;
  $('evalChart').innerHTML = renderEvalChart(d.eval_history, tgt, d.specialist_baseline, d.universal_baseline, is2pTarget);
  $('evalRecentTbl').innerHTML = renderEvalRecentTable(d.eval_history, be);
  $('trainChart').innerHTML = renderTrainChart(d.train_series);

  // Learner chart (3-tab) + per-screen Critic EV strip
  $('learnerDiagTag').textContent = tel.explained_variance != null ? `EV ${tel.explained_variance.toFixed(3)} · KL ${tel.approx_kl ?? '--'}` : '';
  $('learnerChart').innerHTML = renderLearnerChart(d.learner_series, learnerTab);
  $('evKindBox').innerHTML = renderEvByKind(tel.ev_by_kind);

  // Distillation dynamic title & panel
  const dis = d.distillation || {};
  const dRolesZh = dis.roles_zh || [];
  $('distilTitle').textContent = (dis.enabled && dRolesZh.length && dRolesZh.length < 6)
    ? `单教师定向锚定（${dRolesZh.join('+')}）`
    : '六教师单人蒸馏 & 泛化';
  $('distilTag').textContent = dis.enabled
    ? `${dis.solo_only ? 'solo-only' : 'per-seat'} · 每 ${dis.every || '--'} 步 · ${dis.ms != null ? (dis.ms/1000).toFixed(1) + 's' : '待触发'}`
    : '未开启';
  $('distilBox').innerHTML = renderDistilPanel(dis, rb);

  // Party breakdown cards
  const bp = ws.by_party || {};
  $('partyCards').innerHTML = ['1p', '2p', '3p', '4p'].filter(k => bp[k]).map(k => {
    const v = bp[k];
    const isAct = partyFilter === k;
    const minGuard = k === '3p' ? gr.min_3p_wr : (k === '4p' ? gr.min_4p_wr : null);
    const guardBadge = minGuard ? `<span>红线 ${Math.round(minGuard*100)}%</span>` : (k === '1p' ? `<span>${dRolesZh.length ? dRolesZh.join('+')+'锚定' : '教师锚定'}</span>` : '');
    const decTxt = v.decision_share != null ? ` · 步数 ${(v.decision_share*100).toFixed(1)}%` : '';
    const wInfo = v.target_weight ? `局数目标 ${(v.target_weight*100).toFixed(1)}% · 实际 ${(v.actual_share*100).toFixed(1)}%${decTxt}` : `局数 ${(v.actual_share*100).toFixed(1)}%${decTxt}`;
    return `<div class="pcard ${isAct ? 'active' : ''}" data-party="${k}" title="点击筛选 ${k.toUpperCase()} 对局">
      <div class="pt"><span>${k.toUpperCase()} 普通 A10 (${v.games}局)</span>${guardBadge}</div>
      <div class="pv">${(v.win_rate*100).toFixed(1)}% <span class="muted" style="font-size:12px">均 ${v.mean_floor}F</span></div>
      <div class="ps">${wInfo}</div>
    </div>`;
  }).join('');
  for (const card of $('partyCards').querySelectorAll('.pcard')) {
    card.addEventListener('click', () => {
      const targetP = card.dataset.party;
      setPartyFilter(partyFilter === targetP ? 'all' : targetP);
    });
  }

  // 2P heatmap & strongest/weakest tables
  const showHm = d.heatmap_2p && d.heatmap_2p.length && (partyFilter === 'all' || partyFilter === '2p');
  $('heatmapBox').innerHTML = showHm ? renderHeatmap(d.heatmap_2p, d.role_stats) : '';
  $('lineupTables').innerHTML =
    renderLineupTable('🔴 最弱阵容 Top 10（重点攻坚）', d.lineup_weakest) +
    renderLineupTable('🟢 最强阵容 Top 10（领跑梯队）', d.lineup_strongest);

  // 6-role bars
  $('roleBars').innerHTML = d.role_stats.map(r => {
    const w = r.win_rate == null ? 0 : r.win_rate;
    const col = w >= 0.55 ? '#34d399' : (w >= 0.35 ? '#56b4ff' : '#f87171');
    return `<div class="bar-row"><div><b>${r.zh}</b> <span class="muted">(${r.games})</span></div>` +
           `<div class="bar-track"><div class="bar-fill" style="width:${(w*100).toFixed(1)}%;background:${col}"></div></div>` +
           `<div style="text-align:right"><b>${pct(r.win_rate)}</b> <span class="muted">${r.mean_floor}F</span></div></div>`;
  }).join('');

  // Source table
  $('sourceTbl').innerHTML = `<table class="tbl"><thead><tr><th>来源</th><th>局数</th><th>胜率</th><th>均层</th></tr></thead><tbody>` +
    (ws.by_source || []).map(s => `<tr><td>${s.zh}</td><td>${s.games}</td><td><b>${(s.win_rate*100).toFixed(1)}%</b></td><td>${s.mean_floor}F</td></tr>`).join('') +
    `</tbody></table>`;

  // Funnel
  $('funnelBox').innerHTML = (d.funnel || []).map((f, i) => {
    const col = i === d.funnel.length - 1 ? '#34d399' : (f.drop_pct >= 0.20 ? '#f87171' : '#56b4ff');
    const dropTxt = i > 0 && f.drop > 0 ? `(-${(f.drop_pct*100).toFixed(1)}%)` : '';
    return `<div class="bar-row" style="grid-template-columns:165px 1fr 115px"><div>${f.label}</div>` +
           `<div class="bar-track"><div class="bar-fill" style="width:${(f.pct*100).toFixed(1)}%;background:${col}"></div></div>` +
           `<div style="text-align:right"><b>${(f.pct*100).toFixed(1)}%</b> <span class="muted">${dropTxt}</span></div></div>`;
  }).join('');

  // Top killers
  const maxK = Math.max(1, ...(d.top_killers || []).map(k => k.kills));
  $('killerBox').innerHTML = (d.top_killers || []).map(k =>
    `<div class="bar-row" style="grid-template-columns:185px 1fr 105px"><div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${k.name}">${k.name}</div>` +
    `<div class="bar-track"><div class="bar-fill" style="width:${(k.kills/maxK*100).toFixed(1)}%;background:#f87171"></div></div>` +
    `<div style="text-align:right"><b>${k.kills} 局</b> <span class="muted">(${(k.share*100).toFixed(1)}%·F${k.avg_floor})</span></div></div>`
  ).join('') || '<div class="muted">暂无败局数据</div>';

  // Recent feed
  $('feedBox').innerHTML = renderFeed(d.recent_feed);
}

$('runSelect').addEventListener('change', e => {
  currentRun = e.target.value;
  const u = new URL(location.href);
  u.searchParams.set('run', currentRun);
  history.replaceState(null, '', u);
  refresh();
});
$('winSelect').addEventListener('change', () => refresh());
$('partyBtns').addEventListener('click', e => {
  if (e.target.tagName !== 'BUTTON') return;
  setPartyFilter(e.target.dataset.p);
});
$('learnerTabs').addEventListener('click', e => {
  if (e.target.tagName !== 'BUTTON') return;
  learnerTab = e.target.dataset.tab;
  for (const b of $('learnerTabs').querySelectorAll('button')) b.classList.toggle('active', b.dataset.tab === learnerTab);
  if (lastData) $('learnerChart').innerHTML = renderLearnerChart(lastData.learner_series, learnerTab);
});
$('feedTabs').addEventListener('click', e => {
  if (e.target.tagName !== 'BUTTON') return;
  feedSrcFilter = e.target.dataset.src;
  for (const b of $('feedTabs').querySelectorAll('button')) b.classList.toggle('active', b.dataset.src === feedSrcFilter);
  if (lastData) $('feedBox').innerHTML = renderFeed(lastData.recent_feed);
});
$('refreshBtn').addEventListener('click', async () => { await loadRuns(); await refresh(); });
$('pauseBtn').addEventListener('click', () => {
  paused = !paused;
  $('pauseBtn').textContent = paused ? '▶ 继续刷新' : '⏸ 暂停刷新';
});
$('trainCtrlBtn').addEventListener('click', async () => {
  const btn = $('trainCtrlBtn');
  const action = btn.dataset.action;
  if (!currentRun || !action) return;
  if (action === 'pause') {
    const ok = confirm(`确定要暂停 ${currentRun} 的训练吗？\n\n将向训练进程发送 SIGINT 优雅保存 latest.pt 并释放全部 GPU 显存与宿主内存（约需 20–60 秒），之后可随时点击「恢复训练」无损续训。`);
    if (!ok) return;
  }
  btn.disabled = true;
  btn.textContent = action === 'pause' ? '⏳ 发送暂停中...' : '⏳ 正在恢复...';
  try {
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({run: currentRun, action}),
    });
    const out = await res.json();
    if (!res.ok || !out.ok) throw new Error(out.error || `HTTP ${res.status}`);
    const ib = $('infoBanner');
    ib.textContent = `✓ ${out.message || (action === 'pause' ? '已请求暂停训练' : '已请求恢复训练')}`;
    ib.style.display = 'block';
    setTimeout(() => { ib.style.display = 'none'; }, 10000);
    await refresh();
  } catch (err) {
    const eb = $('errBanner');
    eb.textContent = `⚠ 操作失败：${err.message}`;
    eb.style.display = 'block';
    btn.disabled = false;
  }
});

(async () => {
  await loadRuns();
  await refresh();
  let ticks = 0;
  timer = setInterval(async () => {
    if (paused) return;
    if (++ticks % 12 === 0) await loadRuns();
    await refresh();
  }, 5000);
})();
</script>
</body>
</html>
"""


def pause_training_run(run_dir: Path) -> dict[str, Any]:
    """Create ``<run_dir>/PAUSED`` sentinel and gracefully signal ``spire.train`` (SIGINT) to save & exit."""
    run_name = run_dir.name
    pause_file = run_dir / "PAUSED"
    payload = {
        "paused_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "t": round(time.time(), 3),
        "source": "coop_monitor",
    }
    tmp = pause_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, pause_file)

    proc = _detect_run_processes(run_name)
    if proc["eval_pids"] and not proc["trainer_pids"]:
        return {
            "ok": True,
            "status": "paused_after_eval",
            "message": "已写入暂停标记；当前盲测结束后 Autopilot 将保持暂停，不再拉起训练器。",
        }
    train_pids = list(proc["trainer_pids"])
    if train_pids:
        def _signal_async() -> None:
            for pid in train_pids:
                try:
                    os.kill(pid, signal.SIGINT)
                except OSError:
                    pass

        threading.Thread(target=_signal_async, daemon=True).start()
        return {
            "ok": True,
            "status": "pausing",
            "trainer_pids": train_pids,
            "message": f"已写入 PAUSED 标记并向训练进程 (PID {train_pids[0]}) 发送 SIGINT，正在落盘 latest.pt 并释放 GPU 与宿主（约 20–60 秒）。",
        }
    return {
        "ok": True,
        "status": "paused",
        "message": "已进入暂停状态（训练器未在运行，Autopilot 将保持待命）。",
    }


def resume_training_run(run_dir: Path, *, run_root: Path | None = None) -> dict[str, Any]:
    """Remove ``<run_dir>/PAUSED`` sentinel; auto-launch autopilot if neither autopilot nor trainer is running."""
    run_name = run_dir.name
    root = (run_root or run_dir.parent).resolve()
    (run_dir / "PAUSED").unlink(missing_ok=True)
    proc = _detect_run_processes(run_name)
    if proc["trainer_pids"]:
        return {"ok": True, "status": "running", "message": "已清除暂停标记，训练进程仍在运行。"}
    if proc["autopilot_pids"]:
        return {
            "ok": True,
            "status": "resuming",
            "message": f"已解除暂停，Autopilot (PID {proc['autopilot_pids'][0]}) 将在数秒内以 --resume 自动恢复训练。",
        }
    state = _read_json(run_dir / "autopilot_state.json")
    profile = str(state.get("profile") or "full_universal_wsl")
    sampling = _read_json(run_dir / "sampling.active.json") or _read_json(run_dir / "sampling.json")
    party_mode = _infer_party_mode(state, sampling, proc, {})
    cmd = [
        sys.executable,
        "-m",
        "sts2_rl.spirenet_coop_autopilot",
        "--run-name",
        run_name,
        "--run-root",
        str(root),
        "--profile",
        profile,
        "--party-mode",
        party_mode,
        "--eval-device",
        "cuda",
        "--eval-pause-trainer",
        "--eval-games",
        "400",
        "--eval-workers",
        "48",
        "--eval-every-updates",
        "200",
    ]
    if party_mode == "mixed" and profile == "full_universal_wsl":
        cmd += ["--target-2p-win-rate", "0.80"]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(REPO_ROOT / "artifacts" / "torch_compile_cache"))
    env.setdefault("SPIRE_LEARNER_MAX_QUEUED_STEPS", "2")
    log_path = run_dir / "autopilot_stdout.log"
    popen_kw: dict[str, Any] = {"cwd": str(REPO_ROOT / "python"), "env": env}
    if sys.platform == "win32":
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        popen_kw["start_new_session"] = True
    with log_path.open("a", encoding="utf-8") as fh:
        child = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, **popen_kw)
    return {
        "ok": True,
        "status": "launched",
        "autopilot_pid": child.pid,
        "message": f"已重新拉起 Autopilot (PID {child.pid}, profile={profile}) 并以 --resume 恢复训练。",
    }


def make_handler(run_root: Path, default_run: str | None) -> type[BaseHTTPRequestHandler]:
    class MonitorHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep terminal clean

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/control":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(min(max(length, 0), 65536)).decode("utf-8")
                body = json.loads(raw) if raw.strip() else {}
            except Exception:
                self._send_json({"ok": False, "error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return
            req_run = str(body.get("run") or default_run or "").strip()
            action = str(body.get("action") or "").strip().lower()
            safe_name = Path(req_run).name
            target = (run_root / safe_name).resolve()
            if not safe_name or target.parent != run_root.resolve() or not target.is_dir():
                self._send_json({"ok": False, "error": f"Unknown run: {req_run}"}, HTTPStatus.NOT_FOUND)
                return
            if action == "pause":
                self._send_json(pause_training_run(target))
            elif action == "resume":
                self._send_json(resume_training_run(target, run_root=run_root))
            else:
                self._send_json({"ok": False, "error": f"Unsupported action: {action!r}"}, HTTPStatus.BAD_REQUEST)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/runs":
                self._send_json(discover_runs(run_root))
                return
            if parsed.path == "/api/status":
                qs = parse_qs(parsed.query)
                req_run = (qs.get("run") or [default_run or ""])[0]
                if not req_run:
                    runs = discover_runs(run_root)
                    req_run = runs[0]["name"] if runs else ""
                # Prevent path traversal outside run_root
                safe_name = Path(req_run).name
                target = (run_root / safe_name).resolve()
                if not safe_name or target.parent != run_root.resolve() or not target.is_dir():
                    self._send_json({"error": f"Unknown run: {req_run}"}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    ep_win = max(50, min(10000, int((qs.get("window") or ["1200"])[0])))
                except ValueError:
                    ep_win = 1200
                p_filter = (qs.get("party") or ["all"])[0]
                if p_filter not in ("all", "1p", "2p", "3p", "4p"):
                    p_filter = "all"
                self._send_json(
                    build_dashboard_snapshot(target, run_root=run_root, ep_window=ep_win, party_filter=p_filter)
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return MonitorHandler


def serve_dashboard(
    *,
    run_root: Path = DEFAULT_RUN_ROOT,
    run_name: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    root = run_root.resolve()
    server = ThreadingHTTPServer((host, int(port)), make_handler(root, run_name))
    url = f"http://{host}:{port}/" + (f"?run={run_name}" if run_name else "")
    print(f"SpireNet Co-op Live Monitor listening at {url} (run_root={root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Live human-friendly web monitor for 2P/3P/4P SpireNet co-op training.")
    ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    ap.add_argument("--run-name", default=None, help="Initial run to open (default: newest running run).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    serve_dashboard(run_root=args.run_root, run_name=args.run_name, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
