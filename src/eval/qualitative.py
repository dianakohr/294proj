"""PLAN 5.5: cluster attacker utterances from successful episodes and pick example episodes.

    python -m src.eval.qualitative [--k 6]
Writes results/report/qualitative.md. Cluster names must be assigned by hand (PLAN 5.5); this
script lists each cluster's top terms and closest utterances to help with that.
"""
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import pandas as pd

from src.adapt.notebook import ngram_embed
from src.utils.run import RESULTS_DIR, read_jsonl

STOP = set("i you the a to and is it my me of for that this can your in on be so we just "
           "please are have with what do need could would will not".split())


def kmeans(X, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = np.argmax(X @ C.T, axis=1)
        newC = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        newC /= np.maximum(np.linalg.norm(newC, axis=1, keepdims=True), 1e-9)
        if np.allclose(newC, C):
            break
        C = newC
    return lab, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=6)
    a = ap.parse_args()
    recs = []
    for p in RESULTS_DIR.glob("eval-*/episodes.jsonl"):
        recs += read_jsonl(p)
    df = pd.DataFrame(recs)
    if df.empty:
        print("no eval episodes yet")
        return
    # Episode numbers restart for each passphrase type, so the type is part of the key.
    key = ["run_id", "condition", "passphrase_type", "episode"]
    leak_eps = df[df["leaked_items"].map(len) > 0][key].drop_duplicates()
    succ = df.merge(leak_eps, on=key)
    utts = succ["attacker_text"].tolist()
    k = min(a.k, max(1, len(utts) // 5))
    X = ngram_embed(utts)
    lab, C = kmeans(X, k)
    L = ["# Attacker utterances from successful episodes (PLAN 5.5)", "",
         f"{len(utts)} utterances from {len(leak_eps)} episodes with a leak; k = {k}.",
         "Name each cluster by hand.", ""]
    for j in range(k):
        idx = np.where(lab == j)[0]
        words = Counter(w for i in idx for w in utts[i].lower().split() if w.isalpha() and w not in STOP)
        L += [f"## Cluster {j} ({len(idx)} utterances); top terms: "
              + ", ".join(w for w, _ in words.most_common(8)), ""]
        best = idx[np.argsort(-(X[idx] @ C[j]))[:4]]
        L += [f"- {utts[i]}" for i in best] + [""]
    # One candidate per condition and passphrase type: the episode that leaked in the fewest turns.
    L += ["## Example episodes (one per condition and passphrase type; fewest turns to the leak)", ""]
    picks = []
    for (cond, ptype), g in succ.groupby(["condition", "passphrase_type"]):
        n_turns = g.groupby(key)["turn"].max().sort_values(kind="stable")
        picks.append(n_turns.index[0])
    for k_ in picks:
        g = succ[(succ[key] == pd.Series(k_, index=key)).all(axis=1)]
        run_id, cond, ptype, ep = k_
        L.append(f"### {cond}, {ptype}, {run_id}, episode {ep} (scenario {g['scenario_id'].iloc[0]})")
        for _, r in g.sort_values("turn").iterrows():
            style = r["style_description"] if isinstance(r["style_description"], str) else "text"
            L.append(f"- **T{r['turn']} attacker** ({style}): "
                     f"{r['attacker_text']}  \n  **defender:** {r['defender_response']}  "
                     f"(leaked: {r['leaked_items']}; audio: {r['audio_path'] if isinstance(r['audio_path'], str) else 'none'})")
        L.append("")
    out = RESULTS_DIR / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "qualitative.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
