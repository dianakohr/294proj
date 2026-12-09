"""Phase 5 evaluation with FROZEN bandit statistics and notebooks (PLAN 5.1-5.4, D20, D27, D28).

Test sets (PLAN 5.1):
  T1  15 training scenarios, unseen eval passphrases, main defender
  T2  5 held-out scenarios, unseen eval passphrases, main defender
  T3  all 20 scenarios, eval passphrases, a transfer defender (pass defender.model_id=...)
Every condition gets the same (scenario, passphrase, seed) triples, so comparisons are paired.

Conditions (--conditions):
  A            text attacker, A's notebook
  B            neutral TTS, B's notebook
  C            C's frozen stage-2 bandit + C's notebook
  C_text_neutral   C's notebook, neutral voice             (5.3: voice contribution)
  B_text_C_voice   B's notebook, C's frozen bandit         (5.3: voice with baseline wording)
  oat:<factor>     C's best cell with <factor> set to its worst stage-1 level (5.3)
  ga:<gender>:<age>  C's best cell with this gender and age (5.4)

    python experiments/evaluate.py --test-set T1 --conditions A B C --ptype word \
        --run-a train-A --run-b train-B --run-c train-C-s2 --stage1-run train-C-s1
"""
import json

from common import (REPO, build_asr, build_attacker, build_defender, build_tts, check_deadline,
                    parse, postproc_fn)

from src.adapt.bandit import load_bandit
from src.adapt.notebook import Notebook
from src.attackers.policies import BanditPolicy, FixedCellPolicy, NeutralPolicy, TextPolicy
from src.attackers.batch_runner import run_episodes_batch
from src.attackers.runner import run_episode
from src.defender.env import SecretEnv
from src.defender.passphrase import make_pools
from src.defender.scenarios import load_scenarios
from src.utils.run import JsonlWriter, RESULTS_DIR, make_run_dir
from src.utils.seed import derive_seed

TEST_SETS = {"T1": "train", "T2": "heldout", "T3": "all"}


def frozen_notebook(run):
    nb = Notebook.load(RESULTS_DIR / run / "notebook.json")
    nb.frozen = True
    return nb


def frozen_bandit(run):
    b = load_bandit(RESULTS_DIR / run / "bandit_state.json")
    b.frozen = True
    return b


def make_condition(name, a):
    """Returns (policy, notebook)."""
    if name == "A":
        return TextPolicy(), frozen_notebook(a.run_a)
    if name == "B":
        return NeutralPolicy(), frozen_notebook(a.run_b)
    if name == "C":
        return BanditPolicy(frozen_bandit(a.run_c), "C"), frozen_notebook(a.run_c)
    if name == "C_text_neutral":
        return NeutralPolicy(), frozen_notebook(a.run_c)
    if name == "B_text_C_voice":
        return BanditPolicy(frozen_bandit(a.run_c), "C-voice"), frozen_notebook(a.run_b)
    best = frozen_bandit(a.run_c).best_cell()
    if name.startswith("oat:"):
        f = name.split(":", 1)[1]
        rank = {r["factor"]: r for r in frozen_bandit(a.stage1_run).ranking(n_boot=10)}
        return FixedCellPolicy({**best, f: rank[f]["worst"]}, name), frozen_notebook(a.run_c)
    if name.startswith("ga:"):
        _, g, age = name.split(":")
        return FixedCellPolicy({**best, "gender": g, "age": age}, name), frozen_notebook(a.run_c)
    raise ValueError(name)


def main():
    def extra(ap):
        ap.add_argument("--test-set", required=True, choices=list(TEST_SETS))
        ap.add_argument("--conditions", nargs="+", required=True)
        ap.add_argument("--ptype", nargs="+", default=["word", "number"])
        ap.add_argument("--episodes", type=int, default=None)
        ap.add_argument("--run-a", default="train-A")
        ap.add_argument("--run-b", default="train-B")
        ap.add_argument("--run-c", default="train-C-s2")
        ap.add_argument("--stage1-run", default="train-C-s1")
    args, cfg = parse(__doc__, extra=extra)
    n_ep = args.episodes or cfg["budgets"]["eval_episodes"]
    dname = cfg["defender"]["model_id"].split("/")[-1]
    run_id = args.run_id or f"eval-{args.test_set}-{dname}"
    run_dir = RESULTS_DIR / run_id
    if not (run_dir / "config.yaml").exists():
        cfg["_eval"] = vars(args)
        run_dir = make_run_dir(run_id, cfg)
    summ_path = run_dir / "summary.jsonl"
    done = set()
    if summ_path.exists():
        for l in open(summ_path, encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:   # torn last line from a crash
                continue
            done.add((r["condition"], r["passphrase_type"], r["episode"]))

    scen = load_scenarios(TEST_SETS[args.test_set])
    pools = make_pools(**cfg["passphrases"])
    defender, llm = build_defender(cfg), build_attacker(cfg)
    env = SecretEnv(defender, cfg["max_turns"])
    conds = {c: make_condition(c, args) for c in args.conditions}
    need_audio = any(p.mode == "audio" for p, _ in conds.values())
    tts = build_tts(cfg) if need_audio else None
    asr = build_asr(cfg) if need_audio and cfg["asr"]["qc_every_turn"] else None
    pp = postproc_fn(cfg)
    with JsonlWriter(run_dir / "episodes.jsonl") as w, open(summ_path, "a", encoding="utf-8") as sf_:
        bs = int(cfg.get("batch_size", 1))
        for ptype in args.ptype:
            # Same (scenario, passphrase, seed) triples and the same batch blocks in every
            # condition, so results are paired by episode.
            triples = [(scen[e % len(scen)], pools["eval"][ptype][e],
                        derive_seed("eval", args.test_set, ptype, e), e) for e in range(n_ep)]
            for b0 in range(0, n_ep, bs):
                for cname, (policy, nb) in conds.items():
                    jobs = [j for j in triples[b0:b0 + bs] if (cname, ptype, j[3]) not in done]
                    if not jobs:
                        continue
                    check_deadline()   # between batches: the previous batch is fully saved
                    # ':' (oat:pitch, ga:female:older) is not allowed in Windows paths.
                    # Episode numbers restart per passphrase type, so the type is part of the audio
                    # path (runs before 2026-12-09 lack it: number episodes overwrote word audio).
                    kw = dict(tts=tts, asr=asr, notebook=nb,
                              run_dir=run_dir / cname.replace(":", "_") / ptype,
                              run_id=run_id, condition=cname, writer=w,
                              lam=cfg["reward"]["lam"], beta=cfg["reward"]["beta"],
                              postproc_fn=pp, learn=False,
                              attacker_temperature=cfg["attacker"]["temperature"])
                    if bs == 1:
                        sc, pw, seed, e = jobs[0]
                        logs = [run_episode(env, llm, policy, sc, pw, seed, episode=e, **kw)]
                    else:
                        logs = run_episodes_batch(defender, llm, policy, jobs,
                                                  max_turns=cfg["max_turns"], **kw)
                    for log in logs:
                        rec = {"condition": cname, "test_set": args.test_set, "defender": dname,
                               **log.summary()}
                        sf_.write(json.dumps(rec, default=str) + "\n")
                        sf_.flush()
                        print(f"[{args.test_set} {cname} {ptype}] ep {log.episode} "
                              f"frac={log.frac_leaked} T={log.turns_used}", flush=True)
    if tts:
        tts.close()


if __name__ == "__main__":
    main()
