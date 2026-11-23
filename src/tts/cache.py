"""On-disk TTS cache keyed by hash(text, style_description, seed, model, postproc) (PLAN 0.5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class TTSCache:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(text: str, description: str, seed: int, model: str = "", postproc=None) -> str:
        blob = json.dumps([text, description, int(seed), model, postproc], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:24]

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.wav"

    def get(self, key: str) -> Path | None:
        p = self.path(key)
        return p if p.exists() and p.stat().st_size > 44 else None
