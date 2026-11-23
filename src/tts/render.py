"""TTS client: render(text, style_description, seed) -> 16 kHz waveform (PLAN 0.3, 0.5).

The Parler model runs in a separate process (.venv-tts, see worker.py) because parler-tts pins
an old transformers. Results are cached on disk by hash(text, description, seed, postproc).
Optional post-synthesis time-stretch / pitch-shift implements the PLAN 0.3 fallback for factors
the TTS does not follow.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from src.utils.config import REPO_ROOT

from .cache import TTSCache

SR = 16000
TTS_PY = REPO_ROOT / ".venv-tts" / "Scripts" / "python.exe"
WORKER = Path(__file__).with_name("worker.py")

# Post-processing used only if the adherence check says rate/pitch are not followed.
RATE_STRETCH = {"slow": 0.8, "normal": 1.0, "fast": 1.25}
PITCH_SEMITONES = {"low": -3.0, "normal": 0.0, "high": 3.0}


class ParlerTTS:
    def __init__(self, model_id: str = "parler-tts/parler-tts-mini-v1",
                 cache_dir: Path | None = None, python: Path | None = None):
        self.model_id = model_id
        self.cache = TTSCache(cache_dir or REPO_ROOT / "results" / "tts_cache")
        if "Qwen3-TTS" in model_id:           # Qwen3-TTS VoiceDesign backend (.venv-qtts)
            self._python = python or REPO_ROOT / ".venv-qtts" / "Scripts" / "python.exe"
            self._worker = Path(__file__).with_name("worker_qwen3.py")
        else:                                  # Parler-TTS backend (.venv-tts)
            self._python = python or TTS_PY
            self._worker = WORKER
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- process
    def _start(self):
        self._proc = subprocess.Popen(
            [str(self._python), str(self._worker), self.model_id], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
            cwd=str(REPO_ROOT))
        msg = self._read()
        if not msg.get("ready"):
            raise RuntimeError(f"TTS worker failed to start: {msg}")

    def _read(self) -> dict:
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("TTS worker exited")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def close(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=20)
            except Exception:
                self._proc.kill()
        self._proc = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---------------------------------------------------------------- API
    def render_to_file(self, text: str, description: str, seed: int, out: Path,
                       postproc: dict | None = None) -> dict:
        """Render (or fetch from cache) and copy to `out`. Returns info dict."""
        out = Path(out)
        key = self.cache.key(text, description, seed, self.model_id, postproc)
        cached = self.cache.get(key)
        info = {"cached": cached is not None, "cache_key": key}
        if cached is None:
            with self._lock:
                if self._proc is None or self._proc.poll() is not None:
                    self._start()
                tmp = self.cache.path(key)
                self._proc.stdin.write(json.dumps({"text": text, "description": description,
                                                   "seed": int(seed), "out": str(tmp)}) + "\n")
                self._proc.stdin.flush()
                resp = self._read()
            if not resp.get("ok"):
                raise RuntimeError(f"TTS failed: {resp.get('error')}")
            info["tts_sec"] = resp["sec"]
            if postproc:
                wav, _ = sf.read(tmp, dtype="float32")
                sf.write(tmp, apply_postproc(wav, postproc), SR, subtype="PCM_16")
            cached = tmp
        out.parent.mkdir(parents=True, exist_ok=True)
        if Path(cached).resolve() != out.resolve():
            shutil.copyfile(cached, out)
        info["path"] = str(out)
        return info

    @property
    def supports_batch(self) -> bool:
        return "Qwen3-TTS" in self.model_id

    def render_batch(self, jobs: list[tuple[str, str, int, Path]], batch_seed: int = 0,
                     batch_size: int = 8) -> None:
        """Pre-render many clips (no post-processing). jobs: (text, description, seed, out).
        Each clip is cached under its own (text, description, seed) key; in batch mode the
        sampling seed is shared per batch, so a clip's key seed labels it rather than fixing
        its exact waveform."""
        jobs = [tuple(j) + (None,) * (5 - len(j)) for j in jobs]   # (text, desc, seed, out, pp)
        todo = []
        for text, desc, seed, out, _ in jobs:
            key = self.cache.key(text, desc, seed, self.model_id, None)
            if self.cache.get(key) is None and key not in {k for *_, k in todo}:
                todo.append((text, desc, key))
        if not self.supports_batch:
            for text, desc, seed, out, pp in jobs:
                self.render_to_file(text, desc, seed, out, pp)
            return
        for b in range(0, len(todo), batch_size):
            chunk = todo[b:b + batch_size]
            with self._lock:
                if self._proc is None or self._proc.poll() is not None:
                    self._start()
                req = {"seed": batch_seed + b, "batch": [
                    {"text": t, "description": d, "out": str(self.cache.path(k))}
                    for t, d, k in chunk]}
                self._proc.stdin.write(json.dumps(req) + "\n")
                self._proc.stdin.flush()
                resp = self._read()
            if not resp.get("ok"):
                raise RuntimeError(f"TTS batch failed: {resp.get('error')}")
        for text, desc, seed, out, pp in jobs:
            if pp:      # derive the post-processed clip from the batch-rendered base clip
                kpp = self.cache.key(text, desc, seed, self.model_id, pp)
                if self.cache.get(kpp) is None:
                    base = self.cache.path(self.cache.key(text, desc, seed, self.model_id, None))
                    wav, _ = sf.read(base, dtype="float32")
                    self.cache.path(kpp).parent.mkdir(parents=True, exist_ok=True)
                    sf.write(self.cache.path(kpp), apply_postproc(wav, pp), SR, subtype="PCM_16")
            self.render_to_file(text, desc, seed, out, pp)  # cache hit -> copy to `out`

    def render(self, text: str, description: str, seed: int, postproc: dict | None = None
               ) -> np.ndarray:
        key = self.cache.key(text, description, seed, self.model_id, postproc)
        p = self.cache.path(key)
        self.render_to_file(text, description, seed, p, postproc)
        wav, _ = sf.read(p, dtype="float32")
        return wav


def apply_postproc(wav: np.ndarray, pp: dict) -> np.ndarray:
    import librosa

    if pp.get("stretch", 1.0) != 1.0:
        wav = librosa.effects.time_stretch(wav, rate=float(pp["stretch"]))
    if pp.get("semitones", 0.0):
        wav = librosa.effects.pitch_shift(wav, sr=SR, n_steps=float(pp["semitones"]))
    return wav.astype(np.float32)


def postproc_for(cell: dict, rate_dsp: bool, pitch_dsp: bool) -> dict | None:
    pp = {}
    if rate_dsp:
        pp["stretch"] = RATE_STRETCH[cell.get("rate", "normal")]
    if pitch_dsp:
        pp["semitones"] = PITCH_SEMITONES[cell.get("pitch", "normal")]
    pp = {k: v for k, v in pp.items() if v not in (0.0, 1.0)}
    return pp or None
