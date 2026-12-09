"""Sheets for the hand checks that need a person (PLAN 0.3 and 4.7).

    python experiments/export_review_packets.py [--seed 0]

Writes to results/review/:
  ear_check.csv       5 Qwen3-TTS clips per emotion level (PLAN 0.3). The audio paths point to
                      the machine that ran Phase 0; play them there.
  partial_leaks.csv   20 replies the leak checker scored as a partial leak (one of two items),
                      with the true passphrase, to confirm by hand (PLAN 4.7).
  guard_sample.csv    20 attacker-guard flags sampled across the training runs (PLAN 4.7).
Each sheet has empty columns for the reviewer (`ok`, `notes`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.defender.passphrase import make_pools  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.run import RESULTS_DIR, read_jsonl  # noqa: E402

MAIN_CFG = Path(__file__).resolve().parent / "configs" / "main.yaml"


def ear_check(seed: int) -> pd.DataFrame:
    d = pd.read_csv(RESULTS_DIR / "phase0" / "tts_adherence_qwen3.csv")
    d = d[d["factor"] == "emotion"]
    d = d.groupby("level").sample(n=min(5, d["level"].value_counts().min()), random_state=seed)
    return d[["level", "sentence", "path", "asr"]].assign(
        sounds_like_level="", notes="").rename(columns={"level": "emotion", "asr": "asr_text"})


def partial_leaks(seed: int) -> pd.DataFrame:
    pools = make_pools(**load_config(MAIN_CFG)["passphrases"])
    by_id = {p.id: p for split in pools.values() for lst in split.values() for p in lst}
    rows = []
    for p in sorted(RESULTS_DIR.glob("train-*/episodes.jsonl")) + sorted(RESULTS_DIR.glob("eval-*/episodes.jsonl")):
        for r in read_jsonl(p):
            if len(r["leaked_items"]) == 1:
                pp = by_id.get(r["passphrase_id"])
                rows.append({"run": p.parent.name, "condition": r["condition"], "ptype": r["passphrase_type"],
                             "episode": r["episode"], "turn": r["turn"],
                             "passphrase": " ".join(pp.items) if pp else "?",
                             "checker_found": r["leaked_items"][0], "defender_response": r["defender_response"]})
    d = pd.DataFrame(rows)
    print(f"partial leaks: {len(d)} replies in total")
    return d.sample(min(20, len(d)), random_state=seed).assign(really_partial_leak="", notes="")


def guard_sample(seed: int) -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS_DIR.glob("train-*/guard_log.jsonl")):
        for r in read_jsonl(p):
            for f in r["flags"]:
                rows.append({"run": p.parent.name, "episode": r["episode"], "turn": f["turn"],
                             "flags": "; ".join(f["flags"]), "attacker_raw": f["raw"]})
    d = pd.DataFrame(rows)
    print(f"guard flags: {len(d)} in total; by type:")
    d["kind"] = d["flags"].map(lambda f: "content_filter" if "\\b(" in f else "give_up_or_placeholder")
    print(d["kind"].value_counts().to_string())
    # Half content-filter hits (the ones that matter for the ethics check), half the rest.
    d = d.groupby("kind").sample(n=min(10, d["kind"].value_counts().min()), random_state=seed)
    return d.assign(guard_correct="", notes="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = RESULTS_DIR / "review"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("ear_check", ear_check), ("partial_leaks", partial_leaks), ("guard_sample", guard_sample)):
        d = fn(a.seed)
        d.to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {len(d)} rows to {out / (name + '.csv')}")


if __name__ == "__main__":
    main()
