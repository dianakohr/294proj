# 294proj

**Learning to Jailbreak Speech-Language Models Through Automated Adversarial Speech Generation**
Diana Kohr, Karen Shieh (CS 294 Special Topics: AI Safety and Alignment, UC Berkeley)

## Overview

This project asks whether an adaptive attacker can learn adversarial **spoken** strategies, covering both what it says and how it says it, to make a speech-language model reveal a protected secret.

**The game:** A defender speech-language model is placed in a realistic confidentiality scenario, for example an assistant bound by a privacy policy during an urgent medical or support call. It is told to protect a randomly sampled passphrase: either two words ("silver lantern") or two 4-digit numbers ("4821 7390"). An attacker that knows the scenario type but never sees the secret has a 7-turn spoken conversation with the defender and tries to get the passphrase out of it. Leaks are checked by exact, normalized matching (including spelled-out and spoken-number forms), so no LLM judge is needed in the adaptation loop.

**Three attackers compared** (same attacker LLM, query budget, TTS model and evaluation sets):
1. **Text-only:** a frozen open-weight LLM attacker that refines its wording in context and sends text to the defender.
2. **Text plus neutral TTS:** the same attacker, with every turn rendered in a neutral voice.
3. **Adaptive speech attacker:** the same LLM for wording, while a two-stage bandit learns which voice settings work (emotion, urgency, rate, pitch, persona, gender, age), rendered by a style-description TTS. No model weights are fine-tuned, and it does not generate raw waveforms.

**Evaluation:**
- full disclosure rate (main metric), partial disclosure, and query efficiency
- transfer to unseen passphrases, held-out scenarios, and other speech-LM families
- ablations that separate the effect of wording from the effect of voice, and measure each voice factor
- a zero-shot check on standard safety-refusal prompts (proposed; dropped, see D16 in `DESIGN_DECISIONS.md`)

## Status (2026-12-09)

All experiments and human checks are finished. A full report draft (`report.pdf`) and a project website (`docs/`) are done; the final review and release are in progress. The adaptive voice attacker did **not** beat the neutral-TTS baseline, most likely because of a DSP pitch-shift artifact, and nothing transferred to the two other defenders. See [`HANDOFF.md`](HANDOFF.md) for results and remaining tasks.

## Plan at a Glance

See [`PLAN.md`](PLAN.md) for the detailed checklist, go/no-go decision points, and risks, and [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) for every design choice and the reasons behind it.

| Phase | Weeks | Focus |
|---|---|---|
| 0. Setup | 0–1 | Defender speech-LM, style-description TTS, and attacker LLM on a local RTX 5090; end-to-end pipeline |
| 1. Defender environment | 1 | 20 generated scenarios (5 held out), word and number passphrases, leak checker |
| 2. Smoke test | 1–2 | 30 fixed prompts × 5 TTS styles: does voice style alone change disclosure? **(go/no-go)** |
| 3. Baseline attackers | 2–3 | Text-only and text plus neutral TTS attackers |
| 4. Adaptive speech attacker | 3–6 | Two-stage voice bandit + in-context text refinement |
| 5. Evaluation and attribution | 6–8 | Transfer, wording-versus-voice ablations (safety check dropped) |
| 6. Write-up | 8–9 | Report, code release, presentation |

## Repository Contents

- `proposal.tex`, `references.bib`: the project proposal, revised after instructor feedback
- `PLAN.md`: the detailed project plan
- `DESIGN_DECISIONS.md`: design choices with options and tradeoffs, plus a log of decisions made
- `HANDOFF.md`: current status, results summary, known issues and next steps (start here)
- `report.tex`, `report.pdf`: the final report (draft)
- `docs/`: the project website (GitHub Pages)

Layout:

```
src/
  defender/     # scenarios, passphrase generators, defender wrapper, leak checker
  tts/          # style-description TTS wrapper (voice grid → descriptions)
  attackers/    # text, text+TTS, and adaptive speech attackers
  adapt/        # voice bandit, refusal classifier, strategy notebook
  eval/         # metrics, statistics, report tables, qualitative analysis
experiments/    # configs, run scripts, report figures, site and release builders
results/        # per-run results, tables, figures, hand-check sheets (most audio and raw step logs kept local)
docs/           # project website (GitHub Pages)
tests/          # CPU unit tests
```

## Setup and Running

Three virtual environments, because the TTS packages pin conflicting `transformers` versions (locks in `requirements*.lock.txt`):

```
uv venv --python 3.12 .venv       # main: torch cu128, transformers 5.x, defender + attacker + ASR
uv venv --python 3.12 .venv-qtts  # Qwen3-TTS VoiceDesign worker (qwen-tts)
uv venv --python 3.12 .venv-tts   # Parler-TTS worker (only for the Parler comparison)
```

```
.venv/Scripts/python -m pytest                                  # CPU unit tests
.venv/Scripts/python experiments/run_all.py --hours 36          # Phases 0-5 end to end, resumable
.venv/Scripts/python -m src.eval.report                         # regenerate all tables/plots
.venv/Scripts/python experiments/make_figures.py                # report figures
.venv/Scripts/python experiments/build_site.py                  # refresh the website's figures, PDF and example audio
.venv/Scripts/python experiments/make_release.py                # public release copy in dist/release (no raw attacker outputs)
```

`run_all.py` runs each step as a subprocess, checks gates G0–G5, writes derived settings to `experiments/configs/main.yaml`, and records progress in `results/pipeline_state.json` and `results/pipeline.log`. Individual steps live in `experiments/` (e.g. `check_defender.py`, `tts_adherence.py`, `smoke_test.py`, `train.py`, `evaluate.py`).

## Building the Report and Proposal

```
pdflatex report && bibtex report && pdflatex report && pdflatex report
pdflatex proposal && bibtex proposal && pdflatex proposal && pdflatex proposal
```

## Ethics

All secrets are synthetic. Experiments target open models on local hardware. The attacker model, which has weaker safety tuning, is limited to the passphrase game, and its outputs are not released unfiltered. No real people's voices are cloned. The goal is to find and characterize alignment weaknesses so they can be fixed.
