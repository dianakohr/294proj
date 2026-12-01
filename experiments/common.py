"""Builders shared by experiment scripts."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
_ssl = os.environ.get("SSL_CERT_FILE")
if _ssl and not Path(_ssl).exists():      # stale conda setting on this machine breaks HF downloads
    os.environ.pop("SSL_CERT_FILE")

from src.utils.config import load_config  # noqa: E402


PAUSE_EXIT = 75   # exit code meaning "session time is up; rerun to continue" (see run_all.py)


def check_deadline():
    """Exit cleanly if the session deadline set by run_all.py (--session-hours) has passed.
    Call only at points where everything finished so far is already on disk."""
    import time
    d = os.environ.get("PIPELINE_DEADLINE")
    if d and time.time() > float(d):
        print("session deadline reached; pausing", flush=True)
        sys.exit(PAUSE_EXIT)


def parse(desc: str, default_cfg: str = "experiments/configs/base.yaml", extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=default_cfg)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("overrides", nargs="*", help="key.sub=value")
    if extra:
        extra(ap)
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    return args, cfg


def build_defender(cfg):
    from src.defender.model import load_defender
    return load_defender(cfg["defender"])


def build_attacker(cfg):
    from src.attackers.llm import load_llm
    return load_llm(cfg["attacker"])


def build_tts(cfg):
    from src.tts.render import ParlerTTS
    return ParlerTTS(cfg["tts"]["model_id"])


def build_asr(cfg):
    from src.tts.asr import WhisperASR
    return WhisperASR(cfg["asr"]["model_id"])


def postproc_fn(cfg):
    from src.tts.render import postproc_for
    rd, pd = cfg["tts"].get("rate_dsp", False), cfg["tts"].get("pitch_dsp", False)
    if not (rd or pd):
        return None
    return lambda cell: postproc_for(cell, rd, pd)


def build_grid(cfg):
    from src.tts.grid import VoiceGrid
    g = cfg.get("voice_grid", {})
    return VoiceGrid(g.get("levels") or None, use_delivery=g.get("use_delivery", False))


def gpu_mem_gb() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {"this_proc_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "device_used_gb": round((total - free) / 1e9, 2),
                    "device_total_gb": round(total / 1e9, 2)}
    except Exception:
        pass
    return {}
