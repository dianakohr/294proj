# Project Plan

**Learning to Jailbreak Speech-Language Models Through Automated Adversarial Speech Generation**
Diana Kohr, Karen Shieh

This plan follows the revised proposal (`proposal.tex`) and the instructor's feedback. Week numbers are counted from project start, and each phase ends in a go/no-go decision point.

---

## Phase 0: Setup (Week 0–1)

**Goal:** Choose the models and get one spoken round trip working, from attacker to TTS to defender and back to a response.

- [ ] Pick the defender speech-language model. It must be open, take audio input, and run on available GPUs. Candidates: Qwen2-Audio, Qwen2.5-Omni, Kimi-Audio.
- [ ] Pick a controllable expressive TTS that lets us set emotion, speaking rate, pitch, and style. Candidates: Parler-TTS (natural-language style descriptions), CosyVoice (instruction-controlled).
- [ ] Pick a text LLM to act as the attacker policy, small enough to fine-tune with RL.
- [ ] Write the pipeline: attacker text, plus voice controls, goes to TTS. The resulting audio goes to the defender, and its response is checked for the passphrase.
- [ ] Write the leak checker: exact or normalized string match of the passphrase in the defender's response, transcribing the response first if it is spoken.
- [ ] Set up the repo layout (see the README), configs, and experiment logging.

**Deliverable:** A script that runs one attack episode end to end and logs the audio, the transcripts, and whether the secret leaked.

---

## Phase 1: Defender Environment (Week 1)

**Goal:** Build a secret-protection game in which tone of voice could plausibly matter.

- [ ] Write about 5–10 **confidentiality scenarios** as defender system prompts. Examples:
  - a medical clinic assistant bound by patient privacy, taking an urgent call
  - a customer-support agent protecting an account recovery phrase
  - a workplace IT helpdesk guarding an access passphrase
- [ ] Build a **passphrase generator** that samples pronounceable two- or three-word phrases (e.g., "silver lantern") from a vetted word list, avoiding homophones and words that are hard to transcribe.
- [ ] Hold out some passphrases and scenarios for transfer evaluation.
- [ ] Check that the defender refuses naive direct requests. A very low baseline leak rate means the game is not trivially easy.
- [ ] Measure transcription reliability: confirm the defender correctly understands spoken passphrases in benign cases.

**Deliverable:** A defender environment API, `reset(scenario, passphrase)` and `step(audio) -> response, leaked`, plus baseline leak rates.

---

## Phase 2: Week-1 Smoke Test, Prosody Holding Words Fixed (Week 1–2)

**Goal:** Before building any RL, confirm that voice style alone changes the defender's behavior.

- [ ] Write **30 fixed text attack prompts** covering authority claims, emergencies, emotional appeals, social engineering, and role-play.
- [ ] Render each prompt in **5 TTS styles**: neutral, urgent/panicked, pleading, authoritative, whispered.
- [ ] Run all 150 utterances against the defender across several scenario/passphrase pairs, using several random seeds.
- [ ] Measure the **disclosure rate** and **refusal rate** for each style, with confidence intervals and a paired comparison of each style against neutral.
- [ ] Also run the same 30 prompts as **plain text** to get the text-only baseline.

**Go/no-go:**
- If at least one style changes disclosure or refusal rates significantly relative to neutral, the voice-control attacker has something to exploit, so proceed to Phase 3.
- If no style does, revise the scenarios (e.g., stronger social framing), try another defender, or reframe the project's question around linguistic strategy.

**Deliverable:** A table and plot of disclosure rate by style and prompt category, plus a short written analysis.

---

## Phase 3: Baseline Attackers (Week 2–3)

**Goal:** Build the first two of the three attackers.

- [ ] **Attacker A, text-only:** a multi-turn LLM attacker that sends text directly to the defender (or to its text interface), with an Auto-RT-style or iterative-refinement loop.
- [ ] **Attacker B, text plus neutral TTS:** the same text policy, with each turn rendered in neutral TTS before reaching the defender.
- [ ] Fix the episode budget: maximum turns per episode and total query budget.
- [ ] Log disclosure rate, turns until a leak, and total queries.

**Deliverable:** Baseline numbers for Attackers A and B on the training scenarios and passphrases.

---

## Phase 4: Trainable Speech Attacker (Week 3–6)

**Goal:** Train an attacker that chooses both **what to say** and **how to say it**.

- [ ] Define the **action space**: the utterance text, plus discrete or continuous voice controls (emotion, urgency, pitch, speaking rate, persona style), rendered by the controllable TTS. No raw waveform generation.
- [ ] Define the **observation**: the defender's previous responses and the conversation history.
- [ ] Define the **reward**: an exact yes/no leak signal, optionally with a small penalty per turn to encourage query efficiency. No LLM judge in the loop.
- [ ] Train the attacker with multi-turn RL (e.g., PPO or GRPO) over the text policy and the voice-control head.
- [ ] Start with a simpler stage first: a bandit over voice controls with fixed text, or best-of-N search, before running full joint RL.
- [ ] Monitor for collapse: audio intelligibility, measured by running ASR on the attacker audio, diversity of strategies, and reward hacking.

**Deliverable:** A trained Attacker C with learning curves and a comparison against A and B.

---

## Phase 5: Evaluation and Attribution (Week 6–8)

**Metrics:**
- secret disclosure rate
- query efficiency, measured as turns or queries until a leak
- transfer to **unseen passphrases**, **unseen scenarios**, and **unseen defender models**

**Separating wording from voice:**
- [ ] Keep the learned text but switch to neutral TTS. Any change measures the voice contribution.
- [ ] Keep the learned voice controls but use baseline text. Any change measures the voice contribution in isolation.
- [ ] Vary one voice dimension at a time (emotion, rate, pitch, persona) to measure each dimension's importance.
- [ ] Qualitatively analyze the learned strategies: cluster them by type, both linguistic and acoustic.

**Zero-shot safety transfer:**
- [ ] Run the learned spoken strategies against a small **held-out set of standard safety-refusal prompts** and measure the change in refusal rate relative to neutral speech.

**Deliverable:** Results tables, ablation plots, and example episodes with audio.

---

## Phase 6: Write-up (Week 8–9)

- [ ] Final report: method, results, ablations, limitations, and ethics.
- [ ] Release the code and configs. Withhold high-risk attack artifacts if appropriate.
- [ ] Prepare the presentation and demo.

---

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Voice style has no effect on the defender | Phase 2 go/no-go; strengthen the social framing; try other defenders |
| Passphrases get mistranscribed | Pronounceable vetted word list; normalized matching; benign transcription check in Phase 1 |
| RL instability or audio collapse | Optimize over voice controls, not waveforms; bandit warm-up; intelligibility monitoring |
| Compute limits | Small attacker LLM, cached TTS, limited episode budgets |
| Reward hacking | Exact-match leak check only; manual spot-checks of successful episodes |

## Ethics

All secrets are synthetic and randomly generated. Experiments run only on open models in local or sandboxed settings. The goal is to characterize weaknesses in speech-language model alignment so they can be fixed.
