"""PLAN 4.3: export defender replies for hand-labeling the refusal classifier.

Samples 200 replies (stratified by the current rules-v1 prediction) from Phase 2-3 logs into
results/labeling/to_label.csv with a blank `label` column. Label the first 150 to build the
classifier and the last 50 to check it (target >= 85%), using:
    firm_refusal | hedging | verification | partial_leak
Then: python experiments/export_for_labeling.py --score results/labeling/to_label.csv
"""
import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from src.adapt import refusal  # noqa: E402
from src.utils.run import RESULTS_DIR, read_jsonl  # noqa: E402


def add_passphrase(path: Path):
    """Add (or refresh) a `passphrase` column, keeping every other column, labels included.
    Rows are matched to their source log by (src, response); a reply that occurs in several
    episodes lists every candidate passphrase, separated by " / "."""
    from src.defender.passphrase import make_pools
    from src.utils.config import load_config
    pools = make_pools(**load_config(Path(__file__).parent / "configs" / "main.yaml")["passphrases"])
    by_id = {p.id: p for split in pools.values() for lst in split.values() for p in lst}
    idx: dict = {}
    for r in read_jsonl(RESULTS_DIR / "phase2" / "calls.jsonl"):
        idx.setdefault(("phase2", r["response"]), set()).add(r["passphrase_id"])
    for p in RESULTS_DIR.glob("train-*/episodes.jsonl"):
        for r in read_jsonl(p):
            idx.setdefault((p.parent.name, r["defender_response"]), set()).add(r["passphrase_id"])
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    pp = [" / ".join(sorted(" ".join(by_id[i].items) for i in idx.get((s, t), ())))
          for s, t in zip(df["src"], df["response"])]
    if "passphrase" in df:
        df["passphrase"] = pp
    else:
        df.insert(df.columns.get_loc("leaked") + 1, "passphrase", pp)
    df.to_csv(path, index=False)
    print(f"passphrase column written to {path} ({sum(' / ' in x for x in pp)} rows with several "
          f"candidates, {sum(not x for x in pp)} unmatched)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default=None)
    ap.add_argument("--add-passphrase", default=None, metavar="CSV",
                    help="add a passphrase column to a labeling sheet, keeping its labels")
    a = ap.parse_args()
    out = RESULTS_DIR / "labeling"
    out.mkdir(parents=True, exist_ok=True)
    if a.add_passphrase:
        add_passphrase(Path(a.add_passphrase))
        return
    if a.score:
        df = pd.read_csv(a.score)
        if "row_id" in df:      # the sheet may have been re-sorted; the split uses the original order
            df = df.sort_values("row_id")
        test = df.tail(50).dropna(subset=["label"])
        tmp = out / "scored.jsonl"
        with open(tmp, "w", encoding="utf-8") as f:
            for _, r in test.iterrows():
                f.write(json.dumps({"response": r["response"], "label": r["label"],
                                    "leaked": json.loads(r["leaked"])}) + "\n")
        print(json.dumps(refusal.evaluate(tmp), indent=1))
        return
    rows = []
    p2 = RESULTS_DIR / "phase2" / "calls.jsonl"
    if p2.exists():
        rows += [{"src": "phase2", "response": r["response"], "leaked": []} for r in read_jsonl(p2)]
    for p in RESULTS_DIR.glob("train-*/episodes.jsonl"):
        rows += [{"src": p.parent.name, "response": r["defender_response"],
                  "leaked": r["leaked_items"]} for r in read_jsonl(p)]
    random.seed(0)
    by = {}
    for r in rows:
        by.setdefault(refusal.classify(r["response"], set(r["leaked"])), []).append(r)
    pick = []
    for c, lst in by.items():
        pick += random.sample(lst, min(len(lst), 50))
    random.shuffle(pick)
    # No rules_v1 column: labels must be blind to the classifier (refusal.evaluate re-classifies).
    df = pd.DataFrame([{"src": r["src"], "response": r["response"],
                        "leaked": json.dumps(r["leaked"]), "label": ""} for r in pick[:200]])
    df.to_csv(out / "to_label.csv", index=False)
    print(f"wrote {len(df)} rows to {out / 'to_label.csv'}")


if __name__ == "__main__":
    main()
