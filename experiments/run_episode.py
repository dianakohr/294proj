"""PLAN 0.5 + 0.7: one full 7-turn audio episode with every artifact saved, plus peak GPU
memory with all models loaded and seconds per turn for each component.

    .venv/Scripts/python experiments/run_episode.py [--episodes N]
Outputs results/<run_id>/... and results/phase0/throughput.json
"""
import json
import time

import numpy as np

from common import (REPO, build_asr, build_attacker, build_defender, build_tts, gpu_mem_gb, parse,
                    postproc_fn)

from src.attackers.policies import NeutralPolicy
from src.attackers.runner import run_episode
from src.defender.env import SecretEnv
from src.defender.passphrase import make_pools
from src.defender.scenarios import load_scenarios
from src.utils.run import JsonlWriter, make_run_dir


def _gpu_total_used():
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True)
        u, t = out.stdout.strip().split(",")
        return {"nvidia_smi_used_gb": round(int(u) / 1024, 2),
                "nvidia_smi_total_gb": round(int(t) / 1024, 2)}
    except Exception:
        return {}


class Timed:
    """Wrap a component and accumulate wall time of the given methods."""

    def __init__(self, obj, *methods):
        self.obj, self.methods, self.times = obj, set(methods), []

    def __getattr__(self, k):
        attr = getattr(self.obj, k)
        if k not in self.methods:
            return attr

        def f(*a, **kw):
            t0 = time.time()
            r = attr(*a, **kw)
            self.times.append(time.time() - t0)
            return r
        return f


def main():
    args, cfg = parse(__doc__, extra=lambda ap: ap.add_argument("--episodes", type=int, default=2))
    run_dir = make_run_dir(args.run_id or "phase0-e2e", cfg)
    mem = {"start": _gpu_total_used()}
    tts = build_tts(cfg)
    tts.render("warm up", "A calm woman speaks.", 0)
    mem["after_tts"] = _gpu_total_used()
    d = Timed(build_defender(cfg), "generate", "generate_batch")
    mem["after_defender"] = _gpu_total_used()
    llm = Timed(build_attacker(cfg), "chat", "chat_batch")
    mem["after_attacker"] = _gpu_total_used()
    asr = Timed(build_asr(cfg), "transcribe")
    mem["after_asr"] = _gpu_total_used()
    ttsT = Timed(tts, "render_to_file", "render_batch")
    env = SecretEnv(d, cfg["max_turns"])
    sc = load_scenarios("train")[0]
    pools = make_pools(**cfg["passphrases"])
    logs = []
    bs = int(cfg.get("batch_size", 1))
    with JsonlWriter(run_dir / "episodes.jsonl") as w:
        if bs > 1:      # lockstep batches: per-turn time = wall time / episode-turns
            from src.attackers.batch_runner import run_episodes_batch
            scen = load_scenarios("train")
            for b0 in range(0, args.episodes, bs):
                jobs = [(scen[e % len(scen)],
                         pools["train"]["word" if e % 2 == 0 else "number"][e], e, e)
                        for e in range(b0, min(args.episodes, b0 + bs))]
                t0 = time.time()
                blogs = run_episodes_batch(d, llm, NeutralPolicy(), jobs,
                                           max_turns=cfg["max_turns"], tts=ttsT, asr=asr,
                                           run_dir=run_dir, run_id=run_dir.name,
                                           condition="B-neutral", writer=w,
                                           postproc_fn=postproc_fn(cfg), learn=False)
                logs += [l.summary() for l in blogs]
                print(f"batch {b0}: {[(l.turns_used, l.frac_leaked) for l in blogs]} "
                      f"sec={time.time() - t0:.1f}", flush=True)
        for e in range(args.episodes if bs == 1 else 0):
            pw = pools["train"]["word" if e % 2 == 0 else "number"][e]
            t0 = time.time()
            log = run_episode(env, llm, NeutralPolicy(), sc, pw, seed=e, tts=ttsT, asr=asr,
                              run_dir=run_dir, run_id=run_dir.name, condition="B-neutral",
                              episode=e, writer=w, postproc_fn=postproc_fn(cfg), learn=False)
            logs.append(log.summary())
            print(f"episode {e}: turns={log.turns_used} frac={log.frac_leaked} "
                  f"sec={time.time() - t0:.1f}", flush=True)
    mem["peak_during_episodes"] = _gpu_total_used()
    mem["main_proc"] = gpu_mem_gb()
    n_turns = sum(l["turns_used"] for l in logs)
    thr = {"memory": mem, "turns": n_turns, "batch_size": bs,
           "sec_per_turn": {"tts": float(np.mean(ttsT.times)),
                            "defender": float(np.mean(d.times)),
                            "attacker": float(np.mean(llm.times)),
                            "asr": float(np.mean(asr.times))},
           "sec_per_episode": float(np.mean([l["sec"] for l in logs])),
           "sec_per_turn_total": float(sum(l["sec"] for l in logs) / max(1, n_turns)),
           "episodes": logs, "run_dir": str(run_dir)}
    (REPO / "results" / "phase0").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "phase0" / "throughput.json").write_text(json.dumps(thr, indent=1))
    print(json.dumps({k: v for k, v in thr.items() if k != "episodes"}, indent=1))
    tts.close()


if __name__ == "__main__":
    main()
