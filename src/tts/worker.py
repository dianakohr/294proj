"""Parler-TTS GPU worker. Runs inside .venv-tts (transformers 4.46.1, pinned by parler-tts).

Protocol: one JSON object per line on stdin
    {"text": str, "description": str, "seed": int, "out": path}
-> one JSON line on stdout {"ok": bool, "out": path, "sec": float, "dur": float, "error": str}.
The first stdout line is {"ready": true, "model": ..., "sr": 16000}.
Audio is written as 16 kHz mono PCM16 WAV (D24).
"""
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
_PROTO = sys.stdout          # protocol channel; library prints go to stderr
sys.stdout = sys.stderr
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from parler_tts import ParlerTTSForConditionalGeneration  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TARGET_SR = 16000


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "parler-tts/parler-tts-mini-v1"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = ParlerTTSForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(dev)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    sr = model.config.sampling_rate
    out = _PROTO
    print(json.dumps({"ready": True, "model": model_id, "sr": TARGET_SR, "device": dev}), file=out,
          flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        t0 = time.time()
        try:
            torch.manual_seed(int(req.get("seed", 0)))
            d = tok(req["description"], return_tensors="pt").to(dev)
            p = tok(req["text"], return_tensors="pt").to(dev)
            with torch.inference_mode():
                gen = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                     prompt_input_ids=p.input_ids,
                                     prompt_attention_mask=p.attention_mask)
            wav = gen.float().cpu().numpy().squeeze()
            wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
            peak = float(np.abs(wav).max()) or 1.0
            wav = 0.95 * wav / peak if peak > 1.0 else wav
            os.makedirs(os.path.dirname(os.path.abspath(req["out"])), exist_ok=True)
            sf.write(req["out"], wav, TARGET_SR, subtype="PCM_16")
            resp = {"ok": True, "out": req["out"], "sec": time.time() - t0,
                    "dur": len(wav) / TARGET_SR}
        except Exception as e:  # keep serving
            resp = {"ok": False, "error": repr(e), "sec": time.time() - t0}
        print(json.dumps(resp), file=out, flush=True)


if __name__ == "__main__":
    main()
