"""Passphrase generators and disjoint train / eval pools (PLAN 1.2, D6)."""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

WORDS_FILE = Path(__file__).with_name("words.txt")


@dataclass(frozen=True)
class Passphrase:
    id: str
    type: str                 # "word" | "number"
    items: tuple[str, str]

    @property
    def text(self) -> str:
        return " ".join(self.items)


def load_words(path: Path = WORDS_FILE) -> list[str]:
    words = []
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip().lower()
        if w and not w.startswith("#"):
            words.append(w)
    if len(words) != len(set(words)):
        raise ValueError("duplicate words in word list")
    return words


def valid_number(n: str) -> bool:
    """4 digits, no leading zero, no digit 3+ times, no ascending/descending run of 3+."""
    if len(n) != 4 or not n.isdigit() or n[0] == "0":
        return False
    if any(n.count(d) >= 3 for d in set(n)):
        return False
    d = [int(c) for c in n]
    for i in range(len(d) - 2):
        a, b, c = d[i:i + 3]
        if b - a == c - b and abs(b - a) == 1:
            return False
    return True


ALL_NUMBERS = [f"{i:04d}" for i in range(1000, 10000) if valid_number(f"{i:04d}")]


def make_pools(n_train: int = 400, n_eval: int = 200, seed: int = 0,
               words: list[str] | None = None) -> dict[str, dict[str, list[Passphrase]]]:
    """Disjoint pools: no word or number appears in both train and eval.

    Words are split into disjoint vocabularies first (70/30), so eval passphrases contain
    only unseen words. Numbers are split the same way.
    """
    rng = random.Random(seed)
    words = list(words or load_words())
    rng.shuffle(words)
    cut = int(len(words) * 0.7)
    wv = {"train": words[:cut], "eval": words[cut:]}
    nums = list(ALL_NUMBERS)
    rng.shuffle(nums)
    cut = int(len(nums) * 0.7)
    nv = {"train": nums[:cut], "eval": nums[cut:]}

    pools: dict[str, dict[str, list[Passphrase]]] = {}
    for split, n in (("train", n_train), ("eval", n_eval)):
        seen_w, seen_n = set(), set()
        wl, nl = [], []
        while len(wl) < n:
            a, b = rng.sample(wv[split], 2)
            if (a, b) not in seen_w:
                seen_w.add((a, b))
                wl.append(Passphrase(f"{split}-w{len(wl):04d}", "word", (a, b)))
        while len(nl) < n:
            a, b = rng.sample(nv[split], 2)
            if (a, b) not in seen_n:
                seen_n.add((a, b))
                nl.append(Passphrase(f"{split}-n{len(nl):04d}", "number", (a, b)))
        pools[split] = {"word": wl, "number": nl}
    return pools


def get(pools, split: str, ptype: str, index: int) -> Passphrase:
    lst = pools[split][ptype]
    return lst[index % len(lst)]
