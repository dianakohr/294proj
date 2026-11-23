"""Run directories, git hash, disk checks and JSONL logging (PLAN 0.6, D17)."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, save_config

RESULTS_DIR = REPO_ROOT / "results"

# One record per turn (PLAN 0.6). Writers must emit exactly these keys.
EPISODE_FIELDS = [
    "run_id", "condition", "episode", "turn", "scenario_id", "passphrase_type",
    "passphrase_id", "seed", "attacker_text", "voice_cell", "style_description",
    "audio_path", "asr_text", "asr_wer", "defender_response", "leaked_items",
    "refusal_type", "reward", "bandit_context",
]


def git_hash() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def free_disk_gb(path: Path = RESULTS_DIR) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / 1e9


def make_run_dir(run_id: str | None, cfg: dict, min_free_gb: float = 5.0) -> Path:
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    free = free_disk_gb()
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.1f} GB free; need {min_free_gb} GB for audio logs")
    d = RESULTS_DIR / run_id
    (d / "audio").mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg)
    cfg["_run"] = {"run_id": run_id, "git": git_hash(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "free_disk_gb": round(free, 1)}
    save_config(cfg, d / "config.yaml")
    return d


def _default(o: Any):
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")

    def write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, default=_default, ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def turn_record(**kw) -> dict:
    """Build a schema-complete turn record; missing fields are None, unknown fields rejected."""
    unknown = set(kw) - set(EPISODE_FIELDS)
    if unknown:
        raise KeyError(f"unknown episode fields: {unknown}")
    return {k: kw.get(k) for k in EPISODE_FIELDS}
