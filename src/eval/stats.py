"""Paired statistics used across phases (PLAN 2.5, 5.2, D15)."""
from __future__ import annotations

import numpy as np
from scipy import stats


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test on paired binary outcomes a (treatment) vs b (control)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10 = int(np.sum(a & ~b))     # treatment yes, control no
    n01 = int(np.sum(~a & b))
    n = n10 + n01
    p = 1.0 if n == 0 else float(stats.binomtest(n10, n, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "p": p}


def paired_bootstrap_diff(a, b, n_boot: int = 5000, seed: int = 0, clusters=None) -> dict:
    """Mean(a - b) with a 95% percentile CI. If `clusters` is given, resample clusters."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(d), (n_boot, len(d)))
        boots = d[idx].mean(axis=1)
    else:
        clusters = np.asarray(clusters)
        uniq = np.unique(clusters)
        groups = [d[clusters == c] for c in uniq]
        boots = np.array([np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))]
                                         ).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi)}


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))
