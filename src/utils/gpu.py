"""GPU memory housekeeping for long runs."""
from __future__ import annotations

import gc
import sys


def release_gpu_cache() -> None:
    """Hand PyTorch's cached-but-unused GPU blocks back to the driver.

    Every call in the episode loop has a different shape (prompt length, clip length, number of
    active episodes), so the caching allocator keeps adding blocks it rarely reuses. Two
    processes share the 24 GB card (this one and the TTS worker); once the card is full Windows
    backs further "GPU" memory with system RAM, which is slow and counts against the commit
    limit. In train-B the main process reached 25.6 GB of GPU commit (8.3 GB of it in system
    RAM) against a 12.4 GB peak of live tensors, and batches slowed from 26 to 40 s per episode.
    Does not touch live tensors or the random state. No-op without CUDA.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return
    gc.collect()
    torch.cuda.empty_cache()
