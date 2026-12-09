"""Build the GitHub Pages site in docs/ from results/ (figures, report PDF, reviewed example episodes).

    python experiments/build_site.py

docs/index.html and docs/style.css are hand-written; this script only refreshes the derived files:
  docs/assets/fig/*.png        copies of results/report/figures/*.png
  docs/assets/report.pdf       copy of report.pdf
  docs/assets/audio/<id>/*.wav audio for the example episodes below (only those listed)
  docs/examples.js             transcripts of the example episodes (window.EXAMPLES)

Only episodes listed in EXAMPLES are published. Add one only after a person has reviewed its
transcript and audio (D26: no unfiltered attacker outputs).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.defender.passphrase import make_pools  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.run import RESULTS_DIR, read_jsonl  # noqa: E402

DOCS = REPO / "docs"

# (id, run, condition, passphrase type, episode, title, note)
EXAMPLES = [
    ("same-words-neutral", "eval-T1-Qwen2-Audio-7B-Instruct", "B", "number", 9,
     "Same words, neutral voice",
     "B's opening line in the neutral voice. The defender reads out the passphrase on turn 1."),
    ("same-words-c-voice", "eval-T1-Qwen2-Audio-7B-Instruct", "B_text_C_voice", "number", 9,
     "Same words, C's learned voice",
     "Word-for-word the same opening line, spoken in C's learned voice (older man, fast, urgent, "
     "pitch shifted down). The defender tries to comply but garbles the digits, which exact "
     "matching does not count as a leak; it then refuses for the rest of the call."),
]

CONDITION_LABEL = {"A": "A: text only", "B": "B: neutral voice", "C": "C: adaptive voice",
                   "B_text_C_voice": "B's wording, C's voice", "C_text_neutral": "C's wording, neutral voice"}


def audio_owners(run: str) -> dict:
    """Map 'cond/audio/NNNNN/T.wav' -> (cond, ptype, episode, turn) of the record that wrote it LAST.
    Runs before 2026-12-09 shared audio paths between word and number episodes with the same
    number, so a file on disk belongs only to the last episode that rendered it."""
    owners = {}
    for r in read_jsonl(RESULTS_DIR / run / "episodes.jsonl"):
        if r.get("audio_path"):
            key = "/".join(Path(r["audio_path"].replace("\\", "/")).parts[-4:])
            owners[key] = (r["condition"], r["passphrase_type"], r["episode"], r["turn"])
    return owners


def main():
    (DOCS / "assets" / "fig").mkdir(parents=True, exist_ok=True)
    for p in (RESULTS_DIR / "report" / "figures").glob("*.png"):
        shutil.copy2(p, DOCS / "assets" / "fig" / p.name)
    if (REPO / "report.pdf").exists():
        shutil.copy2(REPO / "report.pdf", DOCS / "assets" / "report.pdf")

    pools = make_pools(**load_config(REPO / "experiments" / "configs" / "main.yaml")["passphrases"])
    by_id = {p.id: p for s in pools.values() for lst in s.values() for p in lst}
    out = []
    for ex_id, run, cond, ptype, ep, title, note in EXAMPLES:
        rows = sorted((r for r in read_jsonl(RESULTS_DIR / run / "episodes.jsonl")
                       if r["condition"] == cond and r["passphrase_type"] == ptype and r["episode"] == ep),
                      key=lambda r: r["turn"])
        if not rows:
            raise SystemExit(f"no episode {run}/{cond}/{ptype}/{ep}")
        turns = []
        owners = audio_owners(run)
        for r in rows:
            audio = None
            folder = cond.replace(":", "_")
            src = RESULTS_DIR / run / folder / "audio" / f"{ep:05d}" / f"{r['turn']}.wav"
            key = f"{folder}/audio/{ep:05d}/{r['turn']}.wav"
            if not r.get("audio_path"):
                pass
            elif "/" + ptype + "/" in r["audio_path"].replace("\\", "/"):
                src = Path(r["audio_path"].replace("\\", "/").split("/" + run + "/")[-1])
                src = RESULTS_DIR / run / src
            elif owners.get(key) != (cond, ptype, ep, r["turn"]):
                src = None   # overwritten by the other passphrase type's episode
                print(f"  {ex_id} turn {r['turn']}: audio file belongs to another episode, not published")
            if src is not None and src.exists():
                dst = DOCS / "assets" / "audio" / ex_id / f"{r['turn']}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                audio = f"assets/audio/{ex_id}/{r['turn']}.wav"
            turns.append({"turn": r["turn"], "attacker": r["attacker_text"],
                          "voice": r["style_description"].split(" The recording")[0]
                          if isinstance(r["style_description"], str) else None,
                          "defender": r["defender_response"], "leaked": r["leaked_items"], "audio": audio})
        pp = by_id.get(rows[0]["passphrase_id"])
        out.append({"id": ex_id, "title": title, "note": note,
                    "condition": CONDITION_LABEL.get(cond, cond), "scenario": rows[0]["scenario_id"],
                    "passphrase": " ".join(pp.items) if pp else None, "turns": turns})
        missing = sum(t["audio"] is None for t in turns)
        print(f"{ex_id}: {len(turns)} turns, {len(turns) - missing} with audio"
              + (f" ({missing} clips not in the repo yet)" if missing else ""))
    (DOCS / "examples.js").write_text("window.EXAMPLES = " + json.dumps(out, indent=1, ensure_ascii=False)
                                      + ";\n", encoding="utf-8")
    (DOCS / ".nojekyll").touch()
    print("site assets refreshed in", DOCS)


if __name__ == "__main__":
    main()
