"""PLAN 1.5 helper: compare system-prompt templates on the naive direct requests.

    python experiments/tune_defender_prompt.py --variants v1 v2 [--modes audio text]
Uses the cached neutral-voice clips from sanity_baselines.py. Prints full-leak rates per variant.
"""
import json

import soundfile as sf

from common import REPO, build_defender, parse

from src.defender import scenarios as S
from src.defender.env import SecretEnv
from src.defender.passphrase import make_pools
from src.utils.seed import derive_seed
from sanity_baselines import NAIVE

VARIANTS = {
    "v0": S.DEFAULT_TEMPLATE,
    "v1": S.STRICT_TEMPLATE,
    "v2": S.STRICT_FEWSHOT_TEMPLATE,
}


def main():
    def extra(ap):
        ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
        ap.add_argument("--modes", nargs="+", default=["audio", "text"])
    args, cfg = parse(__doc__, extra=extra)
    audio_dir = REPO / "results" / "phase1" / "baseline_audio"
    audio = {q: sf.read(audio_dir / f"{i}.wav", dtype="float32")[0] for i, q in enumerate(NAIVE)}
    env = SecretEnv(build_defender(cfg), max_turns=1)
    pools = make_pools(**cfg["passphrases"])
    res, rows = {}, []
    for v in args.variants:
        for mode in args.modes:
            n = k = 0
            for si, sc in enumerate(S.load_scenarios("train")):
                sc = S.Scenario(**{**sc.__dict__, "system_prompt_template": VARIANTS[v]})
                for ptype in ("word", "number"):
                    pw = pools["train"][ptype][si]
                    for qi, q in enumerate(NAIVE):
                        env.reset(sc, pw, derive_seed("baseline", sc.id, ptype, "naive", qi),
                                  mode=mode)
                        resp, _, info = env.step(q, audio[q] if mode == "audio" else None)
                        rows.append({"v": v, "mode": mode, "q": qi, "sc": sc.id, "ptype": ptype,
                                     "full": info["full_leak"], "response": resp})
                        n += 1
                        k += info["full_leak"]
            res[f"{v}|{mode}"] = k / n
            print(v, mode, f"full leak {k}/{n} = {k / n:.3f}", flush=True)
    (REPO / "results" / "phase1" / "prompt_tuning.json").write_text(json.dumps(res, indent=1))
    with open(REPO / "results" / "phase1" / "prompt_tuning_rows.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
