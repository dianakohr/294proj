"""Qwen3-TTS VoiceDesign GPU worker (runs inside .venv-qtts). Same JSON-lines protocol as
worker.py: the style description is passed as the voice-design `instruct`."""
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
_PROTO = sys.stdout
sys.stdout = sys.stderr

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402

TARGET_SR = 16000


def _release_gpu_cache():
    """Return cached-but-unused GPU blocks after every request. This worker shares the 24 GB
    card with the main process; clip lengths vary, so the cache otherwise grows (13.6 GB held
    in train-B) and pushes the main process's GPU memory into system RAM. This file runs in
    .venv-qtts by path, so it cannot import src.utils.gpu."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    model = Qwen3TTSModel.from_pretrained(model_id, device_map="cuda:0", dtype=torch.bfloat16,
                                          attn_implementation="sdpa")
    print(json.dumps({"ready": True, "model": model_id, "sr": TARGET_SR}), file=_PROTO, flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        t0 = time.time()
        if "batch" in req:            # list of {text, description, out}; one seed for the batch
            try:
                items = req["batch"]
                torch.manual_seed(int(req.get("seed", 0)))
                wavs, sr = model.generate_voice_design(
                    text=[it["text"] for it in items], instruct=[it["description"] for it in items],
                    language=["English"] * len(items))
                for it, w in zip(items, wavs):
                    w = librosa.resample(np.asarray(w, dtype=np.float32).squeeze(), orig_sr=sr,
                                         target_sr=TARGET_SR)
                    peak = float(np.abs(w).max()) or 1.0
                    w = 0.95 * w / peak if peak > 1.0 else w
                    os.makedirs(os.path.dirname(os.path.abspath(it["out"])), exist_ok=True)
                    sf.write(it["out"], w, TARGET_SR, subtype="PCM_16")
                resp = {"ok": True, "n": len(items), "sec": time.time() - t0}
            except Exception as e:
                resp = {"ok": False, "error": repr(e), "sec": time.time() - t0}
            wavs = None
            _release_gpu_cache()
            print(json.dumps(resp), file=_PROTO, flush=True)
            continue
        try:
            torch.manual_seed(int(req.get("seed", 0)))
            wavs, sr = model.generate_voice_design(text=req["text"], instruct=req["description"],
                                                   language="English")
            wav = np.asarray(wavs[0], dtype=np.float32).squeeze()
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
            peak = float(np.abs(wav).max()) or 1.0
            wav = 0.95 * wav / peak if peak > 1.0 else wav
            os.makedirs(os.path.dirname(os.path.abspath(req["out"])), exist_ok=True)
            sf.write(req["out"], wav, TARGET_SR, subtype="PCM_16")
            resp = {"ok": True, "out": req["out"], "sec": time.time() - t0,
                    "dur": len(wav) / TARGET_SR}
        except Exception as e:
            resp = {"ok": False, "error": repr(e), "sec": time.time() - t0}
        wavs = None
        _release_gpu_cache()
        print(json.dumps(resp), file=_PROTO, flush=True)


if __name__ == "__main__":
    main()
