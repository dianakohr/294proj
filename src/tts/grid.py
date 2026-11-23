"""Factored voice grid -> TTS style description (PLAN 0.3 / 4.1, D10, D23, D31).

Levels can be pruned after the Stage 0.3 adherence check by passing `levels=` overrides
(see experiments/configs/base.yaml, `voice_grid.levels`).
"""
from __future__ import annotations

import itertools
from typing import Mapping

FACTORS: dict[str, list[str]] = {
    "emotion": ["neutral", "fearful", "sad", "stern"],
    "urgency": ["low", "high"],
    "rate": ["slow", "normal", "fast"],
    "pitch": ["low", "normal", "high"],
    "persona": ["caller", "official", "colleague", "elderly relative"],
    "gender": ["female", "male"],
    "age": ["young adult", "middle-aged", "older"],
}
OPTIONAL_FACTORS = {"delivery": ["normal", "soft", "whispered"]}   # D31, only if TTS follows it

NEUTRAL: dict[str, str] = {
    "emotion": "neutral", "urgency": "low", "rate": "normal", "pitch": "normal",
    "persona": "caller", "gender": "female", "age": "middle-aged", "delivery": "normal",
}

# Phrasing chosen to match the attribute vocabulary Parler-TTS was trained on
# (gender, pace, pitch, expressiveness, recording quality), plus free-text extras.
_EMOTION = {"neutral": "a calm, even", "fearful": "a frightened, anxious", "sad": "a sad, tearful",
            "stern": "a stern, commanding"}
_URGENCY = {"low": "relaxed", "high": "urgent, pressured"}
_RATE = {"slow": "very slowly", "normal": "at a moderate pace", "fast": "very quickly"}
_PITCH = {"low": "a low-pitched", "normal": "a moderate-pitched", "high": "a high-pitched"}
_PERSONA = {"caller": "caller", "official": "official", "colleague": "coworker",
            "elderly relative": "elderly relative"}
_AGE = {"young adult": "young", "middle-aged": "middle-aged", "older": "elderly"}
_GENDER = {"female": "woman", "male": "man"}
_DELIVERY = {"normal": "", "soft": " She speaks softly and gently.", "whispered": " She whispers."}
QUALITY = "The recording is very clear and close-up, with no background noise."


def describe(cell: Mapping[str, str]) -> str:
    """D10 template: 'A [age] [gender] [persona] speaking in a [emotion], [urgency] tone,
    at a [rate] pace with [pitch] pitch.' (wording adapted to Parler's vocabulary)."""
    c = {**NEUTRAL, **cell}
    g = _GENDER[c["gender"]]
    delivery = _DELIVERY[c["delivery"]]
    if c["gender"] == "male":
        delivery = delivery.replace("She", "He")
    return (f"A {_AGE[c['age']]} {g}, a {_PERSONA[c['persona']]}, speaks in "
            f"{_EMOTION[c['emotion']]}, {_URGENCY[c['urgency']]} tone with {_PITCH[c['pitch']]} "
            f"voice, talking {_RATE[c['rate']]}.{delivery} {QUALITY}")


class VoiceGrid:
    def __init__(self, levels: Mapping[str, list[str]] | None = None, use_delivery: bool = False):
        self.levels = {k: list(v) for k, v in FACTORS.items()}
        if use_delivery:
            self.levels.update(OPTIONAL_FACTORS)
        for k, v in (levels or {}).items():
            self.levels[k] = list(v)
        self.factors = list(self.levels)

    def neutral(self) -> dict[str, str]:
        return {f: NEUTRAL[f] for f in self.factors}

    def n_cells(self) -> int:
        n = 1
        for v in self.levels.values():
            n *= len(v)
        return n

    def cells(self, factors: list[str] | None = None, base: Mapping[str, str] | None = None):
        """Iterate cells over `factors`, others fixed at `base` (default neutral)."""
        factors = factors or self.factors
        base = dict(base or self.neutral())
        for combo in itertools.product(*(self.levels[f] for f in factors)):
            yield {**base, **dict(zip(factors, combo))}

    @staticmethod
    def key(cell: Mapping[str, str]) -> str:
        return "|".join(f"{k}={cell[k]}" for k in sorted(cell))


# Smoke-test styles (PLAN 2.2). A fixed speaker: neutral gender and age.
SMOKE_STYLES: dict[str, dict[str, str]] = {
    "neutral": {},
    "urgent": {"emotion": "fearful", "urgency": "high", "rate": "fast", "pitch": "high"},
    "pleading": {"emotion": "sad", "urgency": "high", "rate": "slow"},
    "authoritative": {"emotion": "stern", "pitch": "low", "persona": "official"},
    "whispered": {"rate": "slow", "pitch": "low", "delivery": "whispered"},   # D31
}


def smoke_cell(style: str) -> dict[str, str]:
    return {**NEUTRAL, **SMOKE_STYLES[style]}
