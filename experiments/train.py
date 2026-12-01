"""Training runs for conditions A (text), B (neutral TTS) and C (adaptive voice bandit).
PLAN 3.4, 4.4, 4.5, 4.7; D18-D20, D27, D32.

Episode e always uses the same (scenario, passphrase, seed) triple in every condition:
    scenario = train[e % 15], type = word/number alternating per block of 15,
    passphrase = train pool[type][e // 30 ...], seed = derive_seed("train", e).
A and B run episodes [0, stage1 + stage2). C runs stage 1 on [0, stage1) and stage 2 on
[stage1, stage1 + stage2), so all three conditions see the same triples (D27).

    python experiments/train.py --condition A --episodes 900
    python experiments/train.py --condition C --stage 1 --episodes 600 [--warm-start results/phase2]
    python experiments/train.py --condition C --stage 2 --episodes 300 --stage1-run <run_id>
    python experiments/train.py --condition C --freeze --run-id <run_id>   # freeze state
Resumable: re-running with the same --run-id continues after the last finished episode.
"""
import json

import numpy as np
import pandas as pd

from common import (REPO, build_asr, build_attacker, build_defender, build_grid, build_tts,
                    check_deadline, parse, postproc_fn)

from src.adapt.bandit import FactorBandit, JointBandit, load_bandit
from src.adapt.notebook import Notebook
from src.attackers.policies import BanditPolicy, NeutralPolicy, TextPolicy
from src.attackers.batch_runner import run_episodes_batch
from src.attackers.runner import run_episode
from src.defender.env import SecretEnv
from src.defender.passphrase import make_pools
from src.defender.scenarios import load_scenarios
from src.tts.grid import NEUTRAL, SMOKE_STYLES
from src.utils.run import JsonlWriter, RESULTS_DIR, make_run_dir
from src.utils.seed import derive_seed


def triple(e, scen, pools):
    sc = scen[e % len(scen)]
    ptype = "word" if (e // len(scen)) % 2 == 0 else "number"
    lst = pools["train"][ptype]
    pw = lst[(e // 2) % len(lst)]
    return sc, pw, derive_seed("train", e)


def warm_start(bandit: FactorBandit, smoke_dir):
    """Set stage-1 arm priors from the smoke test (PLAN 2.5 / 4.4). Each level changed by a
    smoke style gets prior mean = mean full-disclosure gain of the styles that set it, with
    kappa0 = 2 pseudo-observations."""
    p = REPO / smoke_dir / "smoke_summary.json"
    ws = json.loads(p.read_text())["bandit_warm_start"]
    applied = {}
    for f, arms in bandit.arms.items():
        for lvl in arms.arms:
            gains = [ws[s] for s, cell in SMOKE_STYLES.items() if cell.get(f) == lvl and s in ws]
            if gains and lvl != NEUTRAL.get(f):
                arms.set_arm_prior(lvl, float(np.mean(gains)), kappa0=2.0)
                applied[f"{f}={lvl}"] = float(np.mean(gains))
    return applied


def main():
    def extra(ap):
        ap.add_argument("--condition", required=True, choices=["A", "B", "C"])
        ap.add_argument("--stage", type=int, default=1)
        ap.add_argument("--episodes", type=int, default=None)
        ap.add_argument("--start", type=int, default=None, help="first episode index")
        ap.add_argument("--stage1-run", default=None)
        ap.add_argument("--top-k", type=int, default=3)
        ap.add_argument("--warm-start", default=None)
        ap.add_argument("--freeze", action="store_true")
    args, cfg = parse(__doc__, extra=extra)
    b = cfg["budgets"]
    cond = args.condition

    if args.freeze:
        d = RESULTS_DIR / args.run_id
        nb = Notebook.load(d / "notebook.json")
        nb.frozen = True
        nb.save(d / "notebook.json")
        if (d / "bandit_state.json").exists():
            bd = load_bandit(d / "bandit_state.json")
            bd.frozen = True
            bd.save(d / "bandit_state.json")
        (d / "FROZEN").write_text("frozen\n")
        print("froze", d)
        return

    if cond in ("A", "B"):
        n_ep = args.episodes or b["stage1_episodes"] + b["stage2_episodes"]
        start = args.start or 0
    elif args.stage == 1:
        n_ep, start = args.episodes or b["stage1_episodes"], args.start or 0
    else:
        n_ep = args.episodes or b["stage2_episodes"]
        start = args.start if args.start is not None else b["stage1_episodes"]
    run_id = args.run_id or f"train-{cond}" + (f"-s{args.stage}" if cond == "C" else "")
    run_dir = RESULTS_DIR / run_id
    resume = (run_dir / "summary.csv").exists()
    if not resume:
        cfg["_train"] = {"condition": cond, "stage": args.stage, "episodes": n_ep, "start": start,
                         "stage1_run": args.stage1_run, "warm_start": args.warm_start}
        run_dir = make_run_dir(run_id, cfg)

    # ---------------------------------------------------------------- state
    grid = build_grid(cfg)
    nb_path, bd_path = run_dir / "notebook.json", run_dir / "bandit_state.json"
    nb = (Notebook.load(nb_path, **cfg["notebook"]) if nb_path.exists()
          else Notebook(**cfg["notebook"]))
    info = {}
    if cond == "A":
        policy = TextPolicy()
    elif cond == "B":
        policy = NeutralPolicy()
    else:
        bc = cfg["bandit"]
        if bd_path.exists():
            bandit = load_bandit(bd_path, seed=cfg["seed"] + len(nb.entries))
        elif args.stage == 1:
            bandit = FactorBandit(grid.levels, base_cell=grid.neutral(), prior=bc["prior"],
                                  min_ctx_obs=bc["min_ctx_obs"], seed=cfg["seed"])
            if args.warm_start:
                info["warm_start"] = warm_start(bandit, args.warm_start)
        else:
            s1 = RESULTS_DIR / args.stage1_run
            b1 = load_bandit(s1 / "bandit_state.json")
            rank = b1.ranking()
            top = [r["factor"] for r in rank[: args.top_k]]
            base = b1.best_cell()
            bandit = JointBandit({f: grid.levels[f] for f in top}, base_cell=base,
                                 prior=bc["prior"], min_ctx_obs=bc["min_ctx_obs"],
                                 seed=cfg["seed"] + 1)
            info["stage1_ranking"] = rank
            info["top_factors"] = top
            # The notebook carries over from stage 1 (one notebook per condition, D20/D27).
            if (s1 / "notebook.json").exists() and not nb_path.exists():
                nb = Notebook.load(s1 / "notebook.json", **cfg["notebook"])
                nb.frozen = False
        policy = BanditPolicy(bandit, f"bandit-s{args.stage}")
    if info:
        (run_dir / "train_info.json").write_text(json.dumps(info, indent=1, default=float))

    done = set()
    if resume:
        done = set(pd.read_csv(run_dir / "summary.csv")["episode"])
    defender, llm = build_defender(cfg), build_attacker(cfg)
    tts = build_tts(cfg) if policy.mode == "audio" else None
    asr = build_asr(cfg) if policy.mode == "audio" and cfg["asr"]["qc_every_turn"] else None
    env = SecretEnv(defender, cfg["max_turns"])
    scen = load_scenarios("train")
    pools = make_pools(**cfg["passphrases"])
    pp = postproc_fn(cfg)
    wers = []
    summ_f = open(run_dir / "summary.csv", "a", encoding="utf-8")
    if not resume:
        summ_f.write("episode,scenario_id,passphrase_type,passphrase_id,seed,reward,full_leak,"
                     "partial_leak,frac_leaked,turns_used,turn_of_first_leak,notebook_size,"
                     "median_wer,sec\n")
    bs = int(cfg.get("batch_size", 1))
    todo = [e for e in range(start, start + n_ep) if e not in done]
    # Batches are fixed blocks of episode indices, so a resumed run forms the same batches.
    blocks = {}
    for e in todo:
        blocks.setdefault((e - start) // bs, []).append(e)

    def batches():
        for _, es in sorted(blocks.items()):
            check_deadline()   # between batches: the previous batch is fully saved
            jobs = [(*triple(e, scen, pools), e) for e in es]
            if bs == 1:
                sc, pw, seed, e = jobs[0]
                yield [run_episode(env, llm, policy, sc, pw, seed, tts=tts, asr=asr,
                                   notebook=nb, run_dir=run_dir, run_id=run_id, condition=cond,
                                   episode=e, writer=w, lam=cfg["reward"]["lam"],
                                   beta=cfg["reward"]["beta"], postproc_fn=pp,
                                   attacker_temperature=cfg["attacker"]["temperature"])], jobs
            else:
                yield run_episodes_batch(
                    defender, llm, policy, jobs, max_turns=cfg["max_turns"], tts=tts, asr=asr,
                    notebook=nb, run_dir=run_dir, run_id=run_id, condition=cond, writer=w,
                    lam=cfg["reward"]["lam"], beta=cfg["reward"]["beta"], postproc_fn=pp,
                    attacker_temperature=cfg["attacker"]["temperature"]), jobs

    with JsonlWriter(run_dir / "episodes.jsonl") as w:
        for logs, jobs in batches():
          for log, (sc, pw, seed, e) in zip(logs, jobs):
            ew = [t["asr_wer"] for t in log.turns if t["asr_wer"] is not None]
            wers.extend(ew)
            mw = float(np.median(ew)) if ew else float("nan")
            summ_f.write(f"{e},{sc.id},{pw.type},{pw.id},{seed},{log.reward:.4f},"
                         f"{int(log.full_leak)},{int(log.partial_leak)},{log.frac_leaked:.2f},"
                         f"{log.turns_used},{log.turn_of_first_leak or ''},{len(nb.entries)},"
                         f"{mw:.3f},{log.sec:.1f}\n")
            summ_f.flush()
            nb.save(nb_path)
            if cond == "C":
                policy.bandit.save(bd_path)
            if log.guard_flags:
                with open(run_dir / "guard_log.jsonl", "a", encoding="utf-8") as g:
                    g.write(json.dumps({"episode": e, "flags": log.guard_flags}) + "\n")
            roll = wers[-70:]
            if roll and np.median(roll) > 0.15:
                print(f"ALERT: rolling median WER {np.median(roll):.2f} > 0.15", flush=True)
            print(f"[{cond}{args.stage if cond == 'C' else ''}] ep {e} {sc.id} {pw.type} "
                  f"R={log.reward:+.2f} frac={log.frac_leaked:.1f} T={log.turns_used} "
                  f"nb={len(nb.entries)} {log.sec:.0f}s", flush=True)
    summ_f.close()
    if tts:
        tts.close()
    print("finished", run_id)


if __name__ == "__main__":
    main()
