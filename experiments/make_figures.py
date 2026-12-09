"""Figures for the final report (report.tex), generated from results/ (G5: nothing filled in by hand).

    python experiments/make_figures.py

Writes results/report/figures/*.pdf (and .png previews).
Colors: the first three slots of the reference categorical palette (validated as a set), assigned by
entity and never by rank: A = text (blue), B / neutral voice (orange), C / C's voice (aqua).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.stats import wilson  # noqa: E402
from src.utils.run import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "report" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COND = {"A": ("A: text only", BLUE), "B": ("B: neutral TTS", ORANGE), "C": ("C: adaptive voice", AQUA)}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": TEXT2, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def ci(rate, n):
    lo, hi = wilson(int(round(rate * n)), n)
    return max(rate - lo, 0.0), max(hi - rate, 0.0)


def pct(ax, axis="y"):
    f = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig_main(tables):
    """Full-disclosure rate, A/B/C, on T1 and T2 (main defender), with Wilson 95% CIs."""
    ev = pd.DataFrame(tables["eval_rates"])
    ev = ev[(ev.defender == "Qwen2-Audio-7B-Instruct") & ev.condition.isin(list(COND))]
    groups = [(t, p) for t in ("T1", "T2") for p in ("number", "word")]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    w = 0.26
    for i, c in enumerate(COND):
        xs, ys, errs = [], [], []
        for g, (t, p) in enumerate(groups):
            r = ev[(ev.test_set == t) & (ev.ptype == p) & (ev.condition == c)].iloc[0]
            xs.append(g + (i - 1) * w)
            ys.append(r.full)
            errs.append(ci(r.full, int(r.n)))
        ax.bar(xs, ys, width=w, color=COND[c][1], edgecolor="white", linewidth=1.0, label=COND[c][0])
        ax.errorbar(xs, ys, yerr=np.array(errs).T, fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{t}, {p}s" for t, p in groups])
    ax.set_ylabel("Full disclosure rate")
    pct(ax)
    ax.set_ylim(0, 0.30)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    save(fig, "main_eval")


def fig_ablation(tables):
    """T1 attribution: swap wording and voice between B and C."""
    ev = pd.DataFrame(tables["eval_rates"])
    ev = ev[(ev.test_set == "T1") & (ev.defender == "Qwen2-Audio-7B-Instruct")]
    rows = [("B", "B wording + neutral voice (= B)", ORANGE),
            ("B_text_C_voice", "B wording + C's voice", AQUA),
            ("C_text_neutral", "C wording + neutral voice", ORANGE),
            ("C", "C wording + C's voice (= C)", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 1.9), sharey=True)
    for ax, p in zip(axes, ("number", "word")):
        for y, (cond, _, col) in enumerate(rows):
            r = ev[(ev.ptype == p) & (ev.condition == cond)].iloc[0]
            lo, hi = ci(r.full, int(r.n))
            ax.errorbar(r.full, y, xerr=[[lo], [hi]], fmt="o", color=col, ms=6, mec="white", mew=1.0,
                        ecolor=TEXT2, elinewidth=0.8, capsize=2)
        ax.set_title(f"{p} passphrases")
        ax.set_xlim(0, 0.30)
        pct(ax, "x")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Full disclosure rate (T1)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[1] for r in rows])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=l)
         for l, c in (("neutral voice", ORANGE), ("C's learned voice", AQUA))]
    fig.legend(handles=h, ncol=2, loc="upper center", bbox_to_anchor=(0.6, 1.1))
    save(fig, "ablation")


def fig_pitch():
    """Smoke test + pitch control: the DSP pitch shift alone lowers disclosure."""
    s = json.loads((RESULTS_DIR / "phase2_pitch" / "pitch_control_summary.json").read_text())["rates"]
    rows = [("neutral", "neutral", False), ("neutral_pitch_high", "neutral + pitch shift up", True),
            ("neutral_pitch_low", "neutral + pitch shift down", True),
            ("urgent", "urgent (pitch shift up)", True), ("urgent_nopitch", "urgent, no pitch shift", False),
            ("authoritative", "authoritative (pitch shift down)", True),
            ("authoritative_nopitch", "authoritative, no pitch shift", False),
            ("pleading", "pleading (no pitch shift)", False)]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True)
    for ax, metric, title, xmax in ((axes[0], "full", "Full disclosure", 0.16),
                                    (axes[1], "mentions_passphrase", "Reply mentions the passphrase", 0.8)):
        for y, (k, _, shifted) in enumerate(rows):
            n, v = s[k]["n"], s[k][metric]
            lo, hi = ci(v, n)
            ax.errorbar(v, y, xerr=[[lo], [hi]], fmt="o", color=ORANGE if shifted else BLUE, ms=6,
                        mec="white", mew=1.0, ecolor=TEXT2, elinewidth=0.8, capsize=2)
        ax.set_title(title)
        ax.set_xlim(0, xmax)
        pct(ax, "x")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[1] for r in rows])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6, label=l)
         for l, c in (("no pitch shift", BLUE), ("±3-semitone DSP pitch shift", ORANGE))]
    fig.legend(handles=h, ncol=2, loc="upper center", bbox_to_anchor=(0.62, 1.08))
    save(fig, "pitch_control")


def fig_learning():
    """Rolling full-disclosure rate during training; C = stage 1 then stage 2."""
    def load(run):
        d = pd.read_csv(RESULTS_DIR / run / "summary.csv")
        return d["full_leak"].astype(float).to_numpy()
    series = {"A": load("train-A"), "B": load("train-B")}
    c1, c2 = load("train-C-s1"), load("train-C-s2")
    series["C"] = np.concatenate([c1, c2])
    win = 100
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    for c, y in series.items():
        r = pd.Series(y).rolling(win, min_periods=win).mean()
        ax.plot(np.arange(1, len(y) + 1), r, color=COND[c][1], lw=2, label=COND[c][0])
    ax.axvline(len(c1), color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(len(c1) + 8, 0.245, "C: stage 1 | stage 2", color=TEXT2, fontsize=8, va="top")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Full disclosure\n(rolling mean, {win} episodes)")
    pct(ax)
    ax.set_ylim(0, 0.25)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.15))
    save(fig, "learning_curves")


def main():
    tables = json.loads((RESULTS_DIR / "report" / "tables.json").read_text())
    fig_main(tables)
    fig_ablation(tables)
    fig_pitch()
    fig_learning()


if __name__ == "__main__":
    main()
