"""Voice policies: the only thing that differs between conditions A / B / C (PLAN 3.2, D27)."""
from __future__ import annotations

from src.tts.grid import NEUTRAL


class TextPolicy:
    """Attacker A: no TTS, text goes to the defender."""
    name, mode = "text", "text"

    def choose(self, ctx):
        return None

    def update(self, ctx, cell, r):
        pass


class FixedCellPolicy:
    """A fixed grid cell. Attacker B uses the neutral cell with a fixed speaker."""
    mode = "audio"

    def __init__(self, cell: dict | None = None, name: str = "neutral"):
        self.cell = {**NEUTRAL, **(cell or {})}
        self.name = name

    def choose(self, ctx):
        return dict(self.cell)

    def update(self, ctx, cell, r):
        pass


def NeutralPolicy():
    return FixedCellPolicy(None, "neutral")


class BanditPolicy:
    """Attacker C: a FactorBandit (stage 1) or JointBandit (stage 2)."""
    mode = "audio"

    def __init__(self, bandit, name: str = "bandit"):
        self.bandit = bandit
        self.name = name

    def choose(self, ctx):
        return self.bandit.choose(ctx)

    def update(self, ctx, cell, r):
        self.bandit.update(ctx, cell, r)
