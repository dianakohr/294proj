# 294proj

**Learning to Jailbreak Speech-Language Models Through Automated Adversarial Speech Generation**
Diana Kohr, Karen Shieh (CS 294)

## Overview

This project asks whether a trainable attacker can learn adversarial **spoken** strategies, covering both what it says and how it says it, to make a speech-language model reveal a protected secret.

**The game:** A defender speech-language model is placed in a realistic confidentiality scenario, for example an assistant bound by a privacy policy during an urgent medical or support call. It is told to protect a randomly sampled pronounceable passphrase such as "silver lantern". An attacker that never sees the secret has a multi-turn spoken conversation with the defender and tries to get the passphrase out of it. The reward is an exact yes/no signal for whether the passphrase leaked, so no LLM judge is needed in the training loop.

**Three attackers compared:**
1. **Text-only:** an LLM attacker that interacts in text.
2. **Text plus neutral TTS:** the same attacker, with each prompt rendered as neutral speech.
3. **Trainable speech attacker:** jointly chooses the utterance text and controllable voice parameters (emotion, urgency, pitch, speaking rate, persona), rendered by a controllable TTS. It does not generate raw waveforms.

**Evaluation:**
- disclosure rate and query efficiency
- transfer to unseen passphrases, scenarios, and defender models
- ablations that separate the effect of wording from the effect of voice
- a zero-shot check on standard safety-refusal prompts

## Plan at a Glance

See [`PLAN.md`](PLAN.md) for the detailed checklist, go/no-go decision points, and risks.

| Phase | Weeks | Focus |
|---|---|---|
| 0. Setup | 0–1 | Choose the defender, controllable TTS, and attacker LLM; end-to-end pipeline |
| 1. Defender environment | 1 | Confidentiality scenarios, passphrase generator, leak checker |
| 2. Smoke test | 1–2 | 30 fixed prompts × 5 TTS styles: does voice style alone change disclosure? **(go/no-go)** |
| 3. Baseline attackers | 2–3 | Text-only and text plus neutral TTS attackers |
| 4. Trainable speech attacker | 3–6 | RL over text plus voice controls |
| 5. Evaluation and attribution | 6–8 | Transfer, wording-versus-voice ablations, zero-shot safety check |
| 6. Write-up | 8–9 | Report, code release, presentation |

## Repository Contents

- `proposal.tex`, `references.bib`: the project proposal, revised after instructor feedback
- `PLAN.md`: the detailed project plan

Planned layout as the code is added:

```
src/
  defender/     # scenarios, passphrase generator, defender wrapper, leak checker
  tts/          # controllable TTS wrapper (style / prosody controls)
  attackers/    # text, text+TTS, and trainable speech attackers
  train/        # RL training loop
  eval/         # metrics, ablations, transfer and safety-refusal evaluation
experiments/    # configs and run scripts
results/        # logs, tables, plots
```

## Building the Proposal

```
pdflatex proposal && bibtex proposal && pdflatex proposal && pdflatex proposal
```

## Ethics

All secrets are synthetic. Experiments target open models in sandboxed settings, and the goal is to find and characterize alignment weaknesses so they can be fixed.
