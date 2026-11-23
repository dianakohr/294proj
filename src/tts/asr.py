"""Whisper ASR for TTS quality control: transcripts, WER, word timestamps (PLAN 0.3, 2.3)."""
from __future__ import annotations

import re

import numpy as np

SR = 16000


def _norm_words(s: str) -> list[str]:
    from src.defender.leak_check import normalize
    return normalize(s).split()


def wer(ref: str, hyp: str) -> float:
    r, h = _norm_words(ref), _norm_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0] = np.arange(len(r) + 1)
    d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return float(d[len(r), len(h)] / len(r))


STOP = set("a an the and or but to of in on at for is are was were be i you it this that my your "
           "me we us our with have has do does can could would will just so if please".split())


def missing_content_words(ref: str, hyp: str) -> list[str]:
    hw = set(_norm_words(hyp))
    return [w for w in _norm_words(ref) if w not in STOP and w not in hw]


def count_syllables(word: str) -> int:
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")):
        n -= 1
    return max(1, n)


class WhisperASR:
    def __init__(self, model_id: str = "openai/whisper-small.en", device: str = "cuda"):
        import torch
        from transformers import pipeline

        self.pipe = pipeline("automatic-speech-recognition", model=model_id, device=device,
                             dtype=torch.float16 if device == "cuda" else torch.float32)

    def transcribe(self, wav: np.ndarray, word_timestamps: bool = False) -> dict:
        kw = {"return_timestamps": "word"} if word_timestamps else {}
        out = self.pipe({"raw": np.asarray(wav, dtype=np.float32), "sampling_rate": SR}, **kw)
        res = {"text": out["text"].strip()}
        if word_timestamps:
            res["words"] = [{"word": c["text"].strip(), "start": c["timestamp"][0],
                             "end": c["timestamp"][1]} for c in out.get("chunks", [])]
        return res

    def speaking_rate(self, wav: np.ndarray) -> float:
        """Syllables per second over the voiced span (first word start -> last word end)."""
        r = self.transcribe(wav, word_timestamps=True)
        words = [w for w in r["words"] if w["start"] is not None and w["end"] is not None]
        if not words:
            return float("nan")
        span = max(1e-3, words[-1]["end"] - words[0]["start"])
        syl = sum(count_syllables(w) for w in _norm_words(r["text"]))
        return syl / span
