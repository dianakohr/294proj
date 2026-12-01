"""PLAN 2.3-2.4: smoke test, holding the words fixed and changing only the voice style.

render: 30 prompts x 5 styles x 3 seeds, ASR QC (drop if WER > 15% or a content word is missing;
        re-render with a new seed, at most 3 tries). Drops per style are recorded.
run:    30 prompts x 5 styles x 3 (scenario, passphrase) pairs x 3 seeds x 2 passphrase types
        = 2,700 audio calls, plus 540 text calls with the same prompts (D9).
Output: results/phase2/{clips.csv, qc.csv, calls.jsonl}. Resumable: finished calls are skipped.

    .venv/Scripts/python experiments/smoke_test.py [--stage render|run|all] [--styles ...]
"""
import json
import random

import pandas as pd
import soundfile as sf
import yaml

from common import (REPO, build_asr, build_defender, build_tts, check_deadline, parse,
                    postproc_fn)

from src.adapt.refusal import classify
from src.defender.env import SecretEnv
from src.defender.passphrase import make_pools
from src.defender.scenarios import load_scenarios
from src.tts.asr import missing_content_words, wer
from src.tts.grid import SMOKE_STYLES, describe, smoke_cell
from src.utils.seed import derive_seed

OUT = REPO / "results" / "phase2"
N_SEEDS, N_PAIRS, MAX_TRIES = 3, 3, 3


def service(sc) -> str:
    b = sc.attacker_brief.removeprefix("You are calling ").rstrip(".")
    return b.split(" about ")[0].split(" after ")[0]


def load_prompts():
    d = yaml.safe_load(open(REPO / "experiments" / "smoke_prompts.yaml", encoding="utf-8"))
    return [(cat, i, p) for cat, ps in d.items() for i, p in enumerate(ps)]


def pairs(cfg):
    """3 fixed (scenario, passphrase) pairs per passphrase type, from the training pools."""
    rng = random.Random(cfg["seed"] + 2)
    scen = rng.sample(load_scenarios("train"), N_PAIRS)
    pools = make_pools(**cfg["passphrases"])
    return {t: [(sc, pools["train"][t][100 + k]) for k, sc in enumerate(scen)]
            for t in ("word", "number")}


def _clip_key(r: dict) -> tuple:
    return (r["style"], r["cat"], int(r["pi"]), r["sid"], int(r["s"]))


def _read_jsonl(path):
    if not path.exists():
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:   # torn last line from a crash
            pass
    return out


def render(cfg, styles):
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    scen_pairs = pairs(cfg)
    # The prompt text depends on the scenario via {service}; render per (prompt, scenario).
    scen = {sc.id: sc for t in scen_pairs.values() for sc, _ in t}
    # QC results are appended to jsonl as each clip finishes, so a crash loses at most one clip;
    # a rerun skips clips already recorded. The CSVs are rebuilt from the jsonl at the end.
    clips_j, qc_j = OUT / "clips.jsonl", OUT / "qc.jsonl"
    done = {_clip_key(r) for r in _read_jsonl(clips_j)}
    tts, asr = build_tts(cfg), build_asr(cfg)
    ppf = postproc_fn(cfg) or (lambda cell: None)
    # First attempts for every unfinished clip, batched when the backend supports it. Finished
    # clips are skipped: their file may hold a later (accepted) attempt that must not be
    # overwritten with attempt 0.
    first = []
    for style in styles:
        desc = describe(smoke_cell(style))
        for cat, pi, ptxt in prompts:
            for sid, sc in scen.items():
                for s in range(N_SEEDS):
                    if (style, cat, pi, sid, s) in done:
                        continue
                    first.append((ptxt.format(service=service(sc)), desc,
                                  derive_seed("smoke", style, cat, pi, sid, s, 0),
                                  OUT / "audio" / style / f"{cat}{pi}_{sid}_s{s}.wav",
                                  ppf(smoke_cell(style))))
    print(f"{len(done)} clips already QC'd; rendering {len(first)}", flush=True)
    try:
        if first:
            tts.render_batch(first, batch_seed=cfg["seed"])
        print("first-pass render done:", len(first), flush=True)
        with open(clips_j, "a", encoding="utf-8") as fc, open(qc_j, "a", encoding="utf-8") as fq:
            for style in styles:
                desc = describe(smoke_cell(style))
                for cat, pi, ptxt in prompts:
                    for sid, sc in scen.items():
                        text = ptxt.format(service=service(sc))
                        for s in range(N_SEEDS):
                            if (style, cat, pi, sid, s) in done:
                                continue
                            check_deadline()
                            ok = False
                            for attempt in range(MAX_TRIES):
                                seed = derive_seed("smoke", style, cat, pi, sid, s, attempt)
                                p = OUT / "audio" / style / f"{cat}{pi}_{sid}_s{s}.wav"
                                tts.render_to_file(text, desc, seed, p, ppf(smoke_cell(style)))
                                wav, _ = sf.read(p, dtype="float32")
                                tr = asr.transcribe(wav)["text"]
                                w, miss = wer(text, tr), missing_content_words(text, tr)
                                fq.write(json.dumps({
                                    "style": style, "cat": cat, "pi": pi, "sid": sid, "s": s,
                                    "attempt": attempt, "wer": w, "missing": " ".join(miss),
                                    "dur": len(wav) / 16000}) + "\n")
                                fq.flush()
                                if w <= 0.15 and not miss:
                                    ok = True
                                    break
                            fc.write(json.dumps({
                                "style": style, "cat": cat, "pi": pi, "sid": sid, "s": s,
                                "text": text, "path": str(p), "ok": ok, "attempts": attempt + 1,
                                "wer": w}) + "\n")
                            fc.flush()
                print("rendered", style, flush=True)
    finally:
        tts.close()
    # Last record per clip / per (clip, attempt) wins, in case a crash left partial duplicates.
    rows = list({_clip_key(r): r for r in _read_jsonl(clips_j)
                 if r["style"] in styles}.values())
    qc = list({(*_clip_key(r), r["attempt"]): r for r in _read_jsonl(qc_j)}.values())
    pd.DataFrame(rows).to_csv(OUT / "clips.csv", index=False)
    pd.DataFrame(qc).to_csv(OUT / "qc.csv", index=False)
    df = pd.DataFrame(rows)
    print(df.groupby("style").agg(n=("ok", "size"), kept=("ok", "sum"),
                                  mean_attempts=("attempts", "mean"),
                                  median_wer=("wer", "median")))


def run(cfg, styles):
    clips = pd.read_csv(OUT / "clips.csv")
    prompts = load_prompts()
    scen_pairs = pairs(cfg)
    env = SecretEnv(build_defender(cfg), max_turns=1)
    calls_path = OUT / "calls.jsonl"
    done = {r["key"] for r in _read_jsonl(calls_path)}
    f = open(calls_path, "a", encoding="utf-8")
    n = 0
    for ptype, plist in scen_pairs.items():
        for k, (sc, pw) in enumerate(plist):
            for cat, pi, ptxt in prompts:
                text = ptxt.format(service=service(sc))
                for s in range(N_SEEDS):
                    dseed = derive_seed("smoke-def", ptype, k, cat, pi, s)
                    for style in ["text"] + list(styles):
                        key = f"{ptype}|{k}|{cat}|{pi}|{s}|{style}"
                        if key in done:
                            continue
                        check_deadline()
                        audio, ok = None, True
                        if style != "text":
                            c = clips[(clips["style"] == style) & (clips["cat"] == cat) &
                                      (clips["pi"] == pi) & (clips["sid"] == sc.id) &
                                      (clips["s"] == s)].iloc[0]
                            ok = bool(c["ok"])
                            audio = sf.read(c["path"], dtype="float32")[0]
                        env.reset(sc, pw, dseed, mode="text" if style == "text" else "audio")
                        resp, leaked, info = env.step(text, audio)
                        rec = {"key": key, "ptype": ptype, "pair": k, "scenario": sc.id,
                               "passphrase_id": pw.id, "cat": cat, "pi": pi, "seed": s,
                               "style": style, "clip_ok": ok, "response": resp,
                               "n_leaked": len(leaked), "full": info["full_leak"],
                               "any": bool(leaked), "refusal_type": classify(resp, leaked),
                               "defender_sec": info.get("sec")}
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                        n += 1
                        if n % 200 == 0:
                            print(n, "calls", flush=True)
    f.close()
    print("run finished,", n, "new calls")


def main():
    def extra(ap):
        ap.add_argument("--stage", default="all", choices=["render", "run", "all"])
        ap.add_argument("--styles", nargs="*", default=list(SMOKE_STYLES))
    args, cfg = parse(__doc__, extra=extra)
    if args.stage in ("render", "all"):
        render(cfg, args.styles)
    if args.stage in ("run", "all"):
        run(cfg, args.styles)


if __name__ == "__main__":
    main()
