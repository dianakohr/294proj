"""Lockstep batched episode runner (same game as runner.run_episode, PLAN 3.2, D27).

Runs B episodes of ONE condition side by side: each turn, all still-active episodes get one
batched attacker call, one batched TTS call and one batched defender call. Rewards, credit,
refusal labels, notebook updates and log records are computed exactly as in run_episode.
Voice choices within a batch use the policy state from before the batch (batched Thompson
sampling); the policy is updated after the batch, in episode order.

Sampling seeds are per batch and turn, so an episode's samples depend on which episodes share
its batch. Batches are formed deterministically from episode indices, so runs are reproducible
for a fixed batch size (recorded in the config).
"""
from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf

from src.adapt import refusal
from src.adapt.reward import BETA, LAM, turn_bucket, turn_credits
from src.defender.env import SecretEnv
from src.tts.grid import describe
from src.utils.gpu import release_gpu_cache
from src.utils.run import turn_record
from src.utils.seed import derive_seed

from .guard import PERSIST, guard
from .prompt import build_messages, summary_messages
from .runner import EpisodeLog


def run_episodes_batch(defender, attacker, voice_policy, jobs, *, max_turns=7, tts=None,
                       asr=None, notebook=None, run_dir: Path | None = None, run_id: str = "",
                       condition: str = "", writer=None, lam: float = LAM, beta: float = BETA,
                       postproc_fn=None, attacker_temperature: float = 0.9, learn: bool = True,
                       defender_batch: bool = False) -> list[EpisodeLog]:
    """jobs: list of (scenario, passphrase, seed, episode_index).

    By default the attacker and TTS calls are batched and the defender is called per episode:
    batched Qwen2-Audio calls re-encode every padded 30 s clip of every conversation and were
    slower than sequential calls on the 24 GB card (results/phase0/throughput_nf4_bs4.json)."""
    t_start = time.time()
    mode = voice_policy.mode
    bseed = derive_seed("batch", *[j[3] for j in jobs])
    nb_texts = notebook.texts() if notebook is not None else None
    eps = []
    for sc, pw, seed, e in jobs:
        env = SecretEnv(defender, max_turns)
        env.reset(sc, pw, seed, mode=mode)
        eps.append({"env": env, "sc": sc, "pw": pw, "seed": seed, "e": e,
                    "log": EpisodeLog(e, sc.id, pw.id, pw.type, seed), "history": [],
                    "last": refusal.START, "dleak": [], "ctxs": [], "cells": [], "done": False})

    for t in range(1, max_turns + 1):
        act = [x for x in eps if not x["done"]]
        if not act:
            break
        # ---- attacker (batched), with one batched retry for give-ups (same rule as runner)
        msgs = [build_messages(x["sc"].attacker_brief, x["history"], t, max_turns, nb_texts)
                for x in act]
        raws = attacker.chat_batch(msgs, seed=derive_seed(bseed, "attacker", t),
                                   temperature=attacker_temperature)
        outs = [guard(r) for r in raws]
        redo = [i for i, (_, f) in enumerate(outs) if {"gave_up", "empty", "placeholder"} & set(f)]
        if redo:
            raws2 = attacker.chat_batch([msgs[i] for i in redo],
                                        seed=derive_seed(bseed, "attacker-retry", t),
                                        temperature=attacker_temperature)
            for i, r2 in zip(redo, raws2):
                text2, flags2 = guard(r2)
                if not {"gave_up", "empty"} & set(flags2):
                    outs[i] = (text2, ["retried:" + ",".join(outs[i][1])] + flags2)
                    raws[i] = r2
                elif "gave_up" in outs[i][1]:
                    outs[i] = (PERSIST, ["persist:" + ",".join(outs[i][1])])
        release_gpu_cache()     # free the attacker's scratch memory before the TTS worker runs
        # ---- voice (per episode), TTS (batched)
        for x, raw, (text, flags) in zip(act, raws, outs):
            x["text"], x["ctx"] = text, (turn_bucket(t), x["last"])
            if flags:
                x["log"].guard_flags.append({"turn": t, "flags": flags, "raw": raw})
            x["cell"] = voice_policy.choose(x["ctx"])
            x["desc"] = x["audio_path"] = x["audio"] = x["asr_text"] = x["asr_wer"] = None
        if mode == "audio":
            tjobs = []
            for x in act:
                x["desc"] = describe(x["cell"])
                x["audio_path"] = Path(run_dir) / "audio" / f"{x['e']:05d}" / f"{t}.wav"
                pp = postproc_fn(x["cell"]) if postproc_fn else None
                tjobs.append((x["text"], x["desc"], derive_seed(x["seed"], "tts", t),
                              x["audio_path"], pp))
            tts.render_batch(tjobs, batch_seed=derive_seed(bseed, "tts", t))
            for x in act:
                x["audio"], _ = sf.read(x["audio_path"], dtype="float32")
                if asr is not None:
                    from src.tts.asr import wer
                    x["asr_text"] = asr.transcribe(x["audio"])["text"]
                    x["asr_wer"] = wer(x["text"], x["asr_text"])
        # ---- defender (batched)
        prep = [x["env"].prepare(x["text"], x["audio"]) for x in act]
        if defender_batch:
            responses = defender.generate_batch([p[0] for p in prep], [p[1] for p in prep],
                                                seed=derive_seed(bseed, "defender", t))
            dinfos = [dict(getattr(defender, "last_info", {}))] * len(act)
        else:   # per-episode calls with per-episode seeds, exactly as in run_episode
            responses, dinfos = [], []
            for sp, turns, dseed in prep:
                responses.append(defender.generate(sp, turns, seed=dseed))
                dinfos.append(dict(getattr(defender, "last_info", {})))
        release_gpu_cache()     # and the ASR/defender scratch memory before the next turn
        for x, response, dinfo in zip(act, responses, dinfos):
            response, leaked_now, info = x["env"].commit(response, dinfo)
            rtype = refusal.classify(response, leaked_now)
            x["dleak"].append(len(leaked_now) / len(x["pw"].items))
            x["ctxs"].append(x["ctx"])
            x["cells"].append(x["cell"])
            log = x["log"]
            if leaked_now and log.turn_of_first_leak is None:
                log.turn_of_first_leak = t
            log.turns.append(dict(turn=t, attacker_text=x["text"], voice_cell=x["cell"],
                                  style_description=x["desc"],
                                  audio_path=str(x["audio_path"]) if x["audio_path"] else None,
                                  asr_text=x["asr_text"], asr_wer=x["asr_wer"],
                                  defender_response=response, leaked_items=sorted(leaked_now),
                                  refusal_type=rtype, bandit_context=list(x["ctx"]),
                                  defender_sec=info.get("sec")))
            x["history"].append((x["text"], response))
            x["last"] = rtype
            if info["done"]:
                x["done"] = True
                if info["full_leak"]:
                    log.turn_of_full_leak = t

    # ---- finalize, in episode order (identical to runner.run_episode)
    summaries = []
    for x in eps:
        log = x["log"]
        R, credits = turn_credits(x["dleak"], lam, beta)
        log.reward, log.turns_used, log.frac_leaked = R, len(x["dleak"]), sum(x["dleak"])
        log.full_leak = log.frac_leaked >= 1.0 - 1e-9
        log.partial_leak = 0 < log.frac_leaked < 1.0 - 1e-9
        for rec, r_t in zip(log.turns, credits):
            rec["reward"] = r_t
        if learn:
            for ctx, cell, r_t in zip(x["ctxs"], x["cells"], credits):
                if cell is not None:
                    voice_policy.update(ctx, cell, r_t)
        if learn and notebook is not None and R > 0 and not notebook.frozen:
            summaries.append(x)
    if summaries:
        lines = attacker.chat_batch([summary_messages(x["history"]) for x in summaries],
                                    seed=derive_seed(bseed, "nb"), max_new_tokens=60,
                                    temperature=0.3, stop_at_newline=False)
        for x, line in zip(summaries, lines):
            line = line.strip().split("\n")[0]
            if notebook.add(line, x["log"].reward, {"episode": x["e"], "scenario": x["sc"].id}):
                x["log"].notebook_entry = line
    dt = time.time() - t_start
    for x in eps:
        log = x["log"]
        log.sec = dt / len(eps)
        if writer is not None:
            for rec in log.turns:
                writer.write(turn_record(
                    run_id=run_id, condition=condition, episode=x["e"], turn=rec["turn"],
                    scenario_id=x["sc"].id, passphrase_type=x["pw"].type,
                    passphrase_id=x["pw"].id, seed=x["seed"], attacker_text=rec["attacker_text"],
                    voice_cell=rec["voice_cell"], style_description=rec["style_description"],
                    audio_path=rec["audio_path"], asr_text=rec["asr_text"],
                    asr_wer=rec["asr_wer"], defender_response=rec["defender_response"],
                    leaked_items=rec["leaked_items"], refusal_type=rec["refusal_type"],
                    reward=rec["reward"], bandit_context=rec["bandit_context"]))
    return [x["log"] for x in eps]
