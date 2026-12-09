"""Check the rules-v1 refusal classifier against the hand labels (PLAN 4.3, D19).

    python experiments/analyze_refusal_labels.py [--labels results/labeling/to_label.csv]

Writes results/labeling/rules_v1_eval.md and rules_v1_eval.json.

The 200 labeled replies were drawn as up to 50 per *predicted* class, so plain accuracy over the
sample over-represents rare predictions. The "weighted" accuracy reweights each predicted class
by how often rules-v1 actually output it during training (C runs = the bandit contexts).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.adapt import refusal  # noqa: E402
from src.eval.stats import wilson  # noqa: E402
from src.utils.run import RESULTS_DIR, read_jsonl  # noqa: E402

C_RUNS = ["train-C-s1", "train-C-s2"]
ALL_RUNS = ["train-A", "train-B", *C_RUNS]


def pred_share(runs):
    cnt = Counter()
    for r in runs:
        for e in read_jsonl(RESULTS_DIR / r / "episodes.jsonl"):
            cnt[refusal.classify(e["defender_response"], set(e["leaked_items"]))] += 1
    tot = sum(cnt.values())
    return {k: v / tot for k, v in cnt.items()}, tot


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%} [{lo:.1%}, {hi:.1%}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(RESULTS_DIR / "labeling" / "to_label.csv"))
    a = ap.parse_args()
    d = pd.read_csv(a.labels, dtype=str, keep_default_na=False)
    d = d.assign(_r=d["row_id"].astype(int)).sort_values("_r")
    d["label"] = d["label"].str.strip()
    assert (d["label"].isin(refusal.CLASSES)).all(), "every row needs one of " + str(refusal.CLASSES)
    leaked = d["leaked"].map(lambda x: set(json.loads(x)) if x else set())
    d["pred"] = [refusal.classify(r, l) for r, l in zip(d["response"], leaked)]
    d["ok"] = d["pred"] == d["label"]

    last50 = d[d["_r"] > len(d) - 50]
    prec = d.groupby("pred")["ok"].mean()
    out = {"version": refusal.VERSION, "n": len(d),
           "acc_all": d["ok"].mean(), "acc_last50": last50["ok"].mean(),
           "precision_by_pred": prec.to_dict(), "target": 0.85}
    L = [f"# rules-v1 vs hand labels (PLAN 4.3)", "",
         f"Target ≥ 85% accuracy. Labels: `{Path(a.labels).name}`, rules in `GUIDE.md`.", "",
         "| Set | Accuracy [95% CI] |", "|---|---|",
         f"| All 200 (rules-v1 was never tuned on them) | {fmt(int(d['ok'].sum()), len(d))} |",
         f"| Last 50 (planned test split) | {fmt(int(last50['ok'].sum()), len(last50))} |"]
    for name, runs in (("C training (bandit contexts)", C_RUNS), ("all training", ALL_RUNS)):
        share, tot = pred_share(runs)
        w = sum(share[k] * prec.get(k, float("nan")) for k in share)
        out[f"weighted_{'C' if runs == C_RUNS else 'all'}"] = w
        out[f"pred_share_{'C' if runs == C_RUNS else 'all'}"] = share
        L.append(f"| Weighted to {name}, {tot} replies | {w:.1%} |")
    L += ["", "## Confusion (rows = hand label, columns = rules-v1)", "",
          pd.crosstab(d["label"], d["pred"], margins=True).to_markdown(), "",
          "## Precision by predicted class (sample has 50 of each)", "",
          "| rules-v1 says | correct |", "|---|---|"]
    L += [f"| {k} | {v:.0%} |" for k, v in prec.items()]
    share_c, _ = pred_share(C_RUNS)
    L += ["", "## How often rules-v1 output each class during C training", "",
          "| class | share |", "|---|---|"] + [f"| {k} | {v:.0%} |" for k, v in sorted(share_c.items(), key=lambda x: -x[1])]
    # Estimated true class mix in C training: sum over predicted classes of share x P(label | pred).
    cond = pd.crosstab(d["pred"], d["label"], normalize="index")
    est = {lab: sum(share_c.get(p, 0) * cond.loc[p, lab] for p in cond.index) for lab in cond.columns}
    out["est_true_mix_C"] = est
    L += ["", "Estimated true mix in C training (from the confusion above): "
          + ", ".join(f"{k} {v:.0%}" for k, v in sorted(est.items(), key=lambda x: -x[1])), ""]
    notes = d[d["notes"].str.strip() != ""] if "notes" in d else d.iloc[0:0]
    hidden = d[(d["label"] == "partial_leak") & (leaked.map(len) == 0)]
    L += [f"Hand-labeled leaks with an empty `leaked` column: {len(hidden)} "
          f"(row_ids {', '.join(hidden['row_id'])}). rules-v1 only sees new leaks; phase2 rows were exported "
          "with `leaked` empty.", "",
          "## Reviewer notes", "", "| note | rows |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in notes["notes"].str.strip().str.lower().value_counts().items()]
    res = RESULTS_DIR / "labeling"
    (res / "rules_v1_eval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (res / "rules_v1_eval.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
