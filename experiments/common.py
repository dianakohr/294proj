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


def prefer_fast_cores():
    """On a hybrid CPU, keep this process (and the workers it starts) on the performance cores
    and opt out of Windows background throttling. The episode loop is limited by one Python
    thread, and a hidden background process is otherwise moved onto efficiency cores for long
    stretches, which made train-A batches take ~280 s instead of ~150 s. No-op elsewhere."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = ctypes.c_void_p(k32.GetCurrentProcess())
        n = ctypes.c_ulong(0)
        k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
        buf = ctypes.create_string_buffer(n.value)
        if not k32.GetSystemCpuSetInformation(buf, n, ctypes.byref(n), None, 0):
            return
        cores, off = {}, 0          # logical processor index -> efficiency class
        while off < n.value:
            size = int.from_bytes(buf.raw[off:off + 4], "little")
            if buf.raw[off + 12:off + 14] == bytes(2):     # processor group 0 only
                cores[buf.raw[off + 14]] = buf.raw[off + 18]
            off += size
        fast = [i for i, c in cores.items() if c == max(cores.values()) and i < 64]
        if 0 < len(fast) < len(cores):
            k32.SetProcessAffinityMask(h, ctypes.c_size_t(sum(1 << i for i in fast)))

        class _Throttle(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                        ("StateMask", ctypes.c_ulong)]
        t = _Throttle(1, 1, 0)      # control execution speed, state 0 = never throttle
        k32.SetProcessInformation(h, 4, ctypes.byref(t), ctypes.sizeof(t))
    except Exception as e:          # never let a tuning step break a run
        print("prefer_fast_cores skipped:", e, flush=True)


prefer_fast_cores()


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
