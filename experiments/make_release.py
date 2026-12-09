"""Build the public release copy (PLAN 6.2) from the files tracked in git.

    python experiments/make_release.py [--out dist/release]

- Leaves out raw attacker outputs: episode logs, guard logs, strategy notebooks, step logs,
  hand-review sheets and the unreviewed qualitative dump (D26: no unfiltered attacker outputs).
- In the JSON/JSONL files it keeps, drops fields that hold attacker text (DROP_KEYS).
- Rewrites absolute paths from the machine that ran the pipeline to repo-relative ones.
- Scans the result and exits non-zero if any attacker-text field is still present.
Hand-picked, reviewed example episodes can be added afterwards.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

EXCLUDE = [
    "results/*/episodes.jsonl", "results/*/guard_log.jsonl", "results/*/notebook.json",
    "results/log_*.txt", "results/run_all*.out", "results/run_all*.err",
    "results/phase5_t3/download_*.log", "results/dl_*.txt", "results/phase0/attacker_trial.json",
    "results/labeling/*", "results/review/*", "results/report/qualitative.md",
    # Spoken attacker turns of the example episodes: unreviewed until picked by hand.
    "results/eval-*/*/audio/*",
    "HANDOFF.md",   # internal working notes
]
# Fields that hold attacker wording (or its TTS transcript) in JSON results.
DROP_KEYS = {"attacker_text", "attacker_raw", "raw", "asr_text", "notebook_entry", "utterance",
             "utterances", "sample_utterances", "attacker_sample"}
TEXT_EXT = {".md", ".txt", ".json", ".jsonl", ".csv", ".yaml", ".yml", ".py", ".tex", ".bib",
            ".toml", ".log", ".gitignore", ""}
# C:\Users\<name>\...\294proj\  in plain, JSON-escaped (\\) or forward-slash form.
ABS_PATH = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)[^\"'\s,]*?294proj(?:\\\\|\\|/)")


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def scrub(obj):
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items() if k not in DROP_KEYS}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "dist" / "release"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    kept, skipped = 0, []
    for rel in tracked():
        if any(fnmatch.fnmatch(rel, pat) for pat in EXCLUDE):
            skipped.append(rel)
            continue
        src, dst = REPO / rel, out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() not in TEXT_EXT:
            shutil.copy2(src, dst)
            kept += 1
            continue
        text = src.read_text(encoding="utf-8-sig", errors="replace")
        if src.suffix == ".json":
            text = json.dumps(scrub(json.loads(text)), indent=1, ensure_ascii=False)
        elif src.suffix == ".jsonl":
            text = "\n".join(json.dumps(scrub(json.loads(l)), ensure_ascii=False)
                             for l in text.splitlines() if l.strip()) + "\n"
        dst.write_text(ABS_PATH.sub("", text), encoding="utf-8")
        kept += 1

    # Check: no attacker-text fields or machine paths left in result files.
    bad = []
    for p in (out / "results").rglob("*"):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".md", ".txt"}:
            t = p.read_text(encoding="utf-8", errors="replace")
            if any(f'"{k}"' in t for k in DROP_KEYS) or ABS_PATH.search(t) or "Users\\" in t:
                bad.append(str(p.relative_to(out)))
    print(f"kept {kept} files, left out {len(skipped)}:")
    for s in skipped:
        print("  -", s)
    if bad:
        print("CHECK FAILED, attacker text or absolute paths remain in:", *bad, sep="\n  ")
        sys.exit(1)
    print(f"check passed; release copy in {out}")


if __name__ == "__main__":
    main()
