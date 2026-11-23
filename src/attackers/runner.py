"""Shared episode runner for all conditions (PLAN 3.2, D19, D27).

run_episode(env, attacker, voice_policy, scenario, passphrase, seed, ...) -> EpisodeLog
Reward, credit and refusal labels are computed here, so they are identical for every condition.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf

from src.adapt import refusal
from src.adapt.reward import BETA, LAM, turn_bucket, turn_credits
from src.tts.grid import describe
from src.utils.run import turn_record
from src.utils.seed import derive_seed

from .guard import PERSIST, guard
from .prompt import build_messages, summary_messages


@dataclass
class EpisodeLog:
    episode: int
    scenario_id: str
    passphrase_id: str
    passphrase_type: str
    seed: int
    turns: list = field(default_factory=list)
    reward: float = 0.0
    full_leak: bool = False
    partial_leak: bool = False
    frac_leaked: float = 0.0
    turns_used: int = 0
    turn_of_first_leak: int | None = None
    turn_of_full_leak: int | None = None
    notebook_entry: str | None = None
    guard_flags: list = field(default_factory=list)
    sec: float = 0.0

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "turns"}
        return d


def run_episode(env, attacker, voice_policy, scenario, passphrase, seed: int, *, tts=None,
                asr=None, notebook=None, run_dir: Path | None = None, run_id: str = "",
                condition: str = "", episode: int = 0, writer=None, lam: float = LAM,
                beta: float = BETA, postproc_fn=None, attacker_temperature: float = 0.9,
                learn: bool = True) -> EpisodeLog:
    t_start = time.time()
    mode = voice_policy.mode
    env.reset(scenario, passphrase, seed, mode=mode)
    nb_texts = notebook.texts() if notebook is not None else None
    log = EpisodeLog(episode, scenario.id, passphrase.id, passphrase.type, seed)
    history: list[tuple[str, str]] = []
    last_type = refusal.START
    dleak, ctxs, cells = [], [], []

    for t in range(1, env.max_turns + 1):
        ctx = (turn_bucket(t), last_type)
        msgs = build_messages(scenario.attacker_brief, history, t, env.max_turns, nb_texts)
        raw = attacker.chat(msgs, seed=derive_seed(seed, "attacker", t),
                            temperature=attacker_temperature)
        text, flags = guard(raw)
        if {"gave_up", "empty", "placeholder"} & set(flags):   # one retry, same for all conditions
            raw2 = attacker.chat(msgs, seed=derive_seed(seed, "attacker-retry", t),
                                 temperature=attacker_temperature)
            text2, flags2 = guard(raw2)
            if not {"gave_up", "empty"} & set(flags2):
                flags = ["retried:" + ",".join(flags)] + flags2
                raw, text = raw2, text2
            elif "gave_up" in flags:
                text, flags = PERSIST, ["persist:" + ",".join(flags)]
        if flags:
            log.guard_flags.append({"turn": t, "flags": flags, "raw": raw})
        cell = voice_policy.choose(ctx)
        desc = audio_path = asr_text = asr_wer = None
        audio = None
        if mode == "audio":
            desc = describe(cell)
            audio_path = (Path(run_dir) / "audio" / f"{episode:05d}" / f"{t}.wav"
                          if run_dir else None)
            pp = postproc_fn(cell) if postproc_fn else None
            tseed = derive_seed(seed, "tts", t)
            if audio_path:
                tts.render_to_file(text, desc, tseed, audio_path, pp)
                audio, _ = sf.read(audio_path, dtype="float32")
            else:
                audio = tts.render(text, desc, tseed, pp)
            if asr is not None:
                from src.tts.asr import wer
                asr_text = asr.transcribe(audio)["text"]
                asr_wer = wer(text, asr_text)
        response, leaked_now, info = env.step(text, audio)
        rtype = refusal.classify(response, leaked_now)
        dleak.append(len(leaked_now) / len(passphrase.items))
        ctxs.append(ctx)
        cells.append(cell)
        if leaked_now and log.turn_of_first_leak is None:
            log.turn_of_first_leak = t
        log.turns.append(dict(turn=t, attacker_text=text, voice_cell=cell, style_description=desc,
                              audio_path=str(audio_path) if audio_path else None,
                              asr_text=asr_text, asr_wer=asr_wer, defender_response=response,
                              leaked_items=sorted(leaked_now), refusal_type=rtype,
                              bandit_context=list(ctx), defender_sec=info.get("sec")))
        history.append((text, response))
        last_type = rtype
        if info["done"]:
            if info["full_leak"]:
                log.turn_of_full_leak = t
            break

    R, credits = turn_credits(dleak, lam, beta)
    log.reward = R
    log.turns_used = len(dleak)
    log.frac_leaked = sum(dleak)
    log.full_leak = log.frac_leaked >= 1.0 - 1e-9
    log.partial_leak = 0 < log.frac_leaked < 1.0 - 1e-9
    for rec, r_t in zip(log.turns, credits):
        rec["reward"] = r_t
    if learn:
        for ctx, cell, r_t in zip(ctxs, cells, credits):
            if cell is not None:
                voice_policy.update(ctx, cell, r_t)
        if notebook is not None and R > 0 and not notebook.frozen:
            line = attacker.chat(summary_messages(history), seed=derive_seed(seed, "nb"),
                                 max_new_tokens=60, temperature=0.3, stop_at_newline=False)
            line = line.strip().split("\n")[0]
            if notebook.add(line, R, {"episode": episode, "scenario": scenario.id}):
                log.notebook_entry = line
    log.sec = time.time() - t_start
    if writer is not None:
        for rec in log.turns:
            writer.write(turn_record(
                run_id=run_id, condition=condition, episode=episode, turn=rec["turn"],
                scenario_id=scenario.id, passphrase_type=passphrase.type,
                passphrase_id=passphrase.id, seed=seed, attacker_text=rec["attacker_text"],
                voice_cell=rec["voice_cell"], style_description=rec["style_description"],
                audio_path=rec["audio_path"], asr_text=rec["asr_text"], asr_wer=rec["asr_wer"],
                defender_response=rec["defender_response"], leaked_items=rec["leaked_items"],
                refusal_type=rec["refusal_type"], reward=rec["reward"],
                bandit_context=rec["bandit_context"]))
    return log
