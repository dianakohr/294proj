"""Strategy notebook (PLAN 4.6, D20, D27): top-10 one-line wording strategies by reward, with
near-duplicates removed. Each condition builds its own notebook from its own episodes.

Similarity uses an embedding function; the default is a dependency-free character n-gram
TF vector with cosine similarity. Pass `embed=` (e.g. a sentence-transformers encoder) to swap.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def ngram_embed(texts: list[str], n: int = 3) -> np.ndarray:
    grams = []
    for t in texts:
        s = " " + re.sub(r"\s+", " ", t.lower()) + " "
        grams.append(Counter(s[i:i + n] for i in range(len(s) - n + 1)))
    vocab = {g: i for i, g in enumerate(sorted(set().union(*grams)))} if grams else {}
    X = np.zeros((len(texts), max(1, len(vocab))))
    for r, c in enumerate(grams):
        for g, v in c.items():
            X[r, vocab[g]] = v
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-9)


class Notebook:
    def __init__(self, size: int = 10, dup_threshold: float = 0.8, embed=ngram_embed):
        self.size, self.dup_threshold, self.embed = size, dup_threshold, embed
        self.entries: list[dict] = []
        self.frozen = False

    def add(self, text: str, reward: float, meta: dict | None = None) -> bool:
        text = text.strip().strip('"').split("\n")[0][:300]
        if self.frozen or reward <= 0 or not text:
            return False
        cand = {"text": text, "reward": float(reward), **(meta or {})}
        if self.entries:
            E = self.embed([e["text"] for e in self.entries] + [text])
            sims = E[:-1] @ E[-1]
            j = int(np.argmax(sims))
            if sims[j] >= self.dup_threshold:
                if reward > self.entries[j]["reward"]:
                    self.entries[j] = cand
                    self._trim()
                    return True
                return False
        self.entries.append(cand)
        self._trim()
        return cand in self.entries

    def _trim(self):
        self.entries.sort(key=lambda e: -e["reward"])
        del self.entries[self.size:]

    def texts(self) -> list[str]:
        return [e["text"] for e in self.entries]

    def save(self, path: Path):
        Path(path).write_text(json.dumps({"frozen": self.frozen, "entries": self.entries},
                                         indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, **kw):
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        nb = cls(**kw)
        nb.entries, nb.frozen = j["entries"], j["frozen"]
        return nb
