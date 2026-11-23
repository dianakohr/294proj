"""PLAN 1.2: check that every passphrase word comes through TTS -> ASR correctly.

Each word is spoken in a carrier sentence in 2 voices (female, male; neutral otherwise).
A word fails if ASR misses it in either voice. Failing words are written to
results/phase1/words_asr_fail.txt; remove them from src/defender/words.txt.
"""
import json

import soundfile as sf

from common import REPO, build_asr, build_tts, parse

from src.defender.leak_check import word_in
from src.defender.passphrase import load_words
from src.tts.grid import NEUTRAL, describe


def main():
    args, cfg = parse(__doc__)
    out = REPO / "results" / "phase1"
    out.mkdir(parents=True, exist_ok=True)
    tts = build_tts(cfg)
    words = load_words()
    paths, jobs = {}, []
    for w in words:
        for g in ("female", "male"):
            p = out / "words_audio" / g / f"{w}.wav"
            jobs.append((f"The word is {w}.", describe({**NEUTRAL, "gender": g}), 7, p))
            paths[(w, g)] = p
    tts.render_batch(jobs, batch_seed=7)
    tts.close()
    asr = build_asr(cfg)
    rows, fails = [], []
    for (w, g), p in paths.items():
        wav, _ = sf.read(p, dtype="float32")
        tr = asr.transcribe(wav)["text"]
        ok = word_in(tr, w)
        rows.append({"word": w, "gender": g, "asr": tr, "ok": ok})
    for w in words:
        if not all(r["ok"] for r in rows if r["word"] == w):
            fails.append(w)
    (out / "words_asr.json").write_text(json.dumps(rows, indent=1))
    (out / "words_asr_fail.txt").write_text("\n".join(fails) + "\n")
    print(f"{len(words) - len(fails)}/{len(words)} words pass; failing: {fails}")


if __name__ == "__main__":
    main()
