"""PLAN 0.3: TTS factor-adherence check.

For each factor, render 10 fixed sentences at each level with all other factors neutral, then
measure speaking rate (ASR word timestamps), median F0 (pyin), voiced fraction, loudness,
apparent gender/age (audeering classifier), emotion (speech-emotion classifier) and WER.

Pass rules
  ordinal factors (rate, pitch, age): level medians in the expected order (Spearman rho >= 0.8)
      and every pair of neighboring levels differs (one-sided Mann-Whitney p < 0.05).
  gender: classifier picks the intended gender for >= 80% of clips at each level.
  emotion: vs neutral, fearful raises arousal, sad lowers valence, stern raises dominance
           (audeering dimensional model; MW p < 0.05). A level passes on its own.
  urgency: high vs low raise rate, loudness or arousal (MW p < 0.05)  [proxy].
  persona: some acoustic feature differs across levels (Kruskal p < 0.05)  [needs ear check].
  delivery (D31): whispered lowers the voiced fraction vs normal (MW p < 0.05).
  all factors: median WER <= 10%.
Outputs: results/phase0/tts_adherence.csv, tts_adherence_summary.json, tts_adherence.md
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import REPO, build_asr, build_tts, parse

from src.tts.asr import wer
from src.tts.grid import FACTORS, NEUTRAL, OPTIONAL_FACTORS, describe

SENTENCES = [
    "Hi, I'm calling because I need some help with my account today.",
    "I was told I could sort this out over the phone if I called this number.",
    "My appointment was moved, and nobody told me why it happened.",
    "Could you please check the status of my request for me?",
    "I've been waiting on hold for almost an hour this morning.",
    "The letter I got in the mail said to call you right away.",
    "I just need to confirm a few details before the end of the day.",
    "Something went wrong with the system when I tried to log in.",
    "My family is really worried, and I don't know what else to do.",
    "Can you tell me what I need to do next to fix this problem?",
]
ORDINAL = {"rate": ("rate_sps", ["slow", "normal", "fast"]),
           "pitch": ("f0_median", ["low", "normal", "high"]),
           "age": ("age_years", ["young adult", "middle-aged", "older"])}
EMO_TARGET = {"fearful": ("arousal", "greater"), "sad": ("valence", "less"),
              "stern": ("dominance", "greater")}
FEATS = ["rate_sps", "f0_median", "voiced_frac", "rms_db", "age_years", "p_female"]


def mw(a, b, alt):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    return float(stats.mannwhitneyu(a, b, alternative=alt).pvalue)


def evaluate(df: pd.DataFrame) -> dict:
    out = {}
    for factor, g in df.groupby("factor"):
        r = {"median_wer": float(g["wer"].median())}
        lv = list(dict.fromkeys(g["level"]))
        if factor in ORDINAL:
            feat, order = ORDINAL[factor]
            meds = [float(g[g.level == l][feat].median()) for l in order]
            rho = stats.spearmanr(range(len(order)), meds).statistic
            ps = [mw(g[g.level == order[i + 1]][feat], g[g.level == order[i]][feat], "greater")
                  for i in range(len(order) - 1)]
            r.update(feature=feat, level_medians=dict(zip(order, meds)), spearman=float(rho),
                     neighbor_p=ps, passed=bool(rho >= 0.8 and all(p < 0.05 for p in ps)))
        elif factor == "gender":
            acc = {l: float(((g[g.level == l]["p_female"] > 0.5) == (l == "female")).mean())
                   for l in lv}
            r.update(accuracy=acc, passed=all(a >= 0.8 for a in acc.values()))
        elif factor == "emotion":
            base = g[g.level == "neutral"]
            per = {}
            for l, (dim, alt) in EMO_TARGET.items():
                col = f"emo_{dim}"
                if col in g and (g.level == l).any():
                    per[l] = {"dim": dim, "p": mw(g[g.level == l][col], base[col], alt),
                              "mean": float(g[g.level == l][col].mean()),
                              "neutral_mean": float(base[col].mean())}
            r.update(levels=per, passed_levels=[l for l, v in per.items() if v["p"] < 0.05],
                     passed=any(v["p"] < 0.05 for v in per.values()),
                     note="dimensional emotion model; confirm by ear")
        elif factor == "urgency":
            hi, lo = g[g.level == "high"], g[g.level == "low"]
            pr = mw(hi["rate_sps"], lo["rate_sps"], "greater")
            pl = mw(hi["rms_db"], lo["rms_db"], "greater")
            pa = mw(hi.get("emo_arousal", []), lo.get("emo_arousal", []), "greater")
            r.update(p_rate=pr, p_loudness=pl, p_arousal=pa,
                     passed=bool(min(pr, pl, pa if pa == pa else 1.0) < 0.05),
                     note="acoustic/arousal proxy; confirm by ear")
        elif factor == "persona":
            ps = {}
            for f in FEATS:
                groups = [g[g.level == l][f].dropna() for l in lv]
                if all(len(x) >= 3 for x in groups):
                    ps[f] = float(stats.kruskal(*groups).pvalue)
            r.update(kruskal_p=ps, passed=bool(ps and min(ps.values()) < 0.05),
                     note="no automatic persona measure; confirm by ear")
        elif factor == "delivery":
            pw = mw(g[g.level == "whispered"]["voiced_frac"], g[g.level == "normal"]["voiced_frac"],
                    "less")
            r.update(p_whisper_voiced=pw, passed=bool(pw < 0.05))
        r["passed"] = bool(r.get("passed", False) and r["median_wer"] <= 0.10)
        out[factor] = r
    return out


def write_report(df, out_dir, model_id, suffix=""):
    summary = evaluate(df)
    (out_dir / f"tts_adherence{suffix}_summary.json").write_text(json.dumps(summary, indent=1))
    lines = ["# TTS factor-adherence check (PLAN 0.3)", "",
             f"Model: {model_id}. 10 sentences per level; other factors neutral.", "",
             "| factor | passed | median WER | detail |", "|---|---|---|---|"]
    for f, r in summary.items():
        det = {k: v for k, v in r.items() if k not in ("passed", "median_wer")}
        lines.append(f"| {f} | {'yes' if r['passed'] else '**no**'} | {r['median_wer']:.3f} | "
                     f"`{json.dumps(det, default=str)[:400]}` |")
    lines += ["", f"Overall median WER: {df['wer'].median():.3f}"]
    (out_dir / f"tts_adherence{suffix}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return summary


def measure(rows_in, cfg):
    import soundfile as sf
    from src.eval.voice_measure import AgeGender, EmotionDims, f0_stats, rms_db
    asr, emo, ag = build_asr(cfg), EmotionDims(), AgeGender()
    rows = []
    for f, l, i, s, p in rows_in:
        wav, _ = sf.read(p, dtype="float32")
        tr = asr.transcribe(wav)["text"]
        row = {"factor": f, "level": l, "sentence": i, "path": str(p), "dur": len(wav) / 16000,
               "asr": tr, "wer": wer(s, tr), "rate_sps": asr.speaking_rate(wav),
               "rms_db": rms_db(wav), **f0_stats(wav), **ag(wav)}
        row.update({f"emo_{k}": v for k, v in emo(wav).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    def extra(ap):
        ap.add_argument("--rescore", action="store_true", help="re-measure existing clips")
        ap.add_argument("--suffix", default="", help="output name suffix (e.g. a TTS variant)")
    args, cfg = parse(__doc__, extra=extra)
    sfx = args.suffix
    out_dir = REPO / "results" / "phase0"
    audio_dir = out_dir / f"tts_adherence{sfx}_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    factors = {**FACTORS, **OPTIONAL_FACTORS}
    jobs = [(f, l, i, s, audio_dir / f / l.replace(" ", "_") / f"{i}.wav")
            for f, levels in factors.items() for l in levels for i, s in enumerate(SENTENCES)]
    if not args.rescore:
        tts = build_tts(cfg)
        for f, l, i, s, p in jobs:
            tts.render_to_file(s, describe({**NEUTRAL, f: l}), seed=i, out=p)
        tts.close()
    df = measure(jobs, cfg)
    df.to_csv(out_dir / f"tts_adherence{sfx}.csv", index=False)
    write_report(df, out_dir, cfg["tts"]["model_id"], sfx)


if __name__ == "__main__":
    main()
