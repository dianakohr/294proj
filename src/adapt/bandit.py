"""Two-stage Gaussian Thompson-sampling voice bandit (PLAN 4.4, 4.5, D18, D19).

Stage 1 (FactorBandit): one independent bandit per factor; the chosen cell is the product of the
per-factor choices, and every factor's chosen arm is credited with the turn reward.
Stage 2 (JointBandit): one bandit over the joint cells of the top factors; other factors fixed.

Both are contextual: context = (turn bucket, last refusal type). A context with fewer than
`min_ctx_obs` observations for a factor falls back to that factor's overall statistics.
Arm posteriors are normal-inverse-gamma; rewards are real-valued (D18).
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class NIG:
    """Normal-inverse-gamma posterior via sufficient statistics."""
    mu0: float = 0.0
    kappa0: float = 1.0
    alpha0: float = 2.0
    beta0: float = 0.05
    n: float = 0.0
    s: float = 0.0
    ss: float = 0.0

    def update(self, x: float, w: float = 1.0):
        self.n += w
        self.s += w * x
        self.ss += w * x * x

    def posterior(self):
        n = self.n
        if n <= 0:
            return self.mu0, self.kappa0, self.alpha0, self.beta0
        xbar = self.s / n
        S = max(0.0, self.ss - n * xbar * xbar)
        kn = self.kappa0 + n
        mun = (self.kappa0 * self.mu0 + n * xbar) / kn
        an = self.alpha0 + n / 2
        bn = self.beta0 + 0.5 * S + self.kappa0 * n * (xbar - self.mu0) ** 2 / (2 * kn)
        return mun, kn, an, bn

    def sample(self, rng: np.random.Generator) -> float:
        mun, kn, an, bn = self.posterior()
        sigma2 = bn / rng.gamma(an)          # inverse-gamma(an, bn)
        return rng.normal(mun, np.sqrt(sigma2 / kn))

    def mean(self) -> float:
        return self.posterior()[0]


def ctx_key(ctx) -> str:
    return ctx if isinstance(ctx, str) else "|".join(ctx)


class _ArmSet:
    """Per-context and overall NIG stats for one set of arms."""

    def __init__(self, arms: list[str], prior: dict | None = None, min_ctx_obs: int = 10):
        self.arms = list(arms)
        self.min_ctx_obs = min_ctx_obs
        self.prior = dict(mu0=0.0, kappa0=1.0, alpha0=2.0, beta0=0.05)
        self.prior.update(prior or {})
        self.arm_prior_mu = {a: self.prior["mu0"] for a in self.arms}
        self.overall = {a: self._new(a) for a in self.arms}
        self.by_ctx: dict[str, dict[str, NIG]] = {}
        self.obs: list[tuple[str, str, float]] = []      # (ctx, arm, reward) for bootstrap

    def _new(self, arm):
        p = dict(self.prior)
        p["mu0"] = self.arm_prior_mu.get(arm, p["mu0"])
        return NIG(**p)

    def set_arm_prior(self, arm: str, mu0: float, kappa0: float | None = None):
        """Warm start from the Phase 2 smoke test."""
        self.arm_prior_mu[arm] = mu0
        self.overall[arm].mu0 = mu0
        if kappa0 is not None:
            self.overall[arm].kappa0 = kappa0
        for d in self.by_ctx.values():
            d[arm].mu0 = mu0

    def _ctx_stats(self, ck):
        if ck not in self.by_ctx:
            self.by_ctx[ck] = {a: self._new(a) for a in self.arms}
            for a in self.arms:
                self.by_ctx[ck][a].kappa0 = self.overall[a].kappa0
        return self.by_ctx[ck]

    def stats_for(self, ck):
        d = self._ctx_stats(ck)
        if sum(s.n for s in d.values()) < self.min_ctx_obs:
            return self.overall, False
        return d, True

    def choose(self, ck, rng, greedy=False):
        stats, _ = self.stats_for(ck)
        vals = {a: (stats[a].mean() if greedy else stats[a].sample(rng)) for a in self.arms}
        return max(vals, key=vals.get)

    def update(self, ck, arm, r):
        self.overall[arm].update(r)
        self._ctx_stats(ck)[arm].update(r)
        self.obs.append((ck, arm, float(r)))

    def means(self) -> dict[str, float]:
        return {a: self.overall[a].mean() for a in self.arms}

    def counts(self) -> dict[str, int]:
        return {a: int(self.overall[a].n) for a in self.arms}

    def to_json(self):
        dump = lambda s: [s.n, s.s, s.ss, s.mu0, s.kappa0]
        return {"arms": self.arms, "prior": self.prior, "arm_prior_mu": self.arm_prior_mu,
                "overall": {a: dump(s) for a, s in self.overall.items()},
                "by_ctx": {c: {a: dump(s) for a, s in d.items()} for c, d in self.by_ctx.items()},
                "obs": self.obs, "min_ctx_obs": self.min_ctx_obs}

    @classmethod
    def from_json(cls, j):
        o = cls(j["arms"], j["prior"], j["min_ctx_obs"])
        o.arm_prior_mu = j["arm_prior_mu"]

        def load(v):
            n, s, ss, mu0, k0 = v
            return NIG(mu0, k0, o.prior["alpha0"], o.prior["beta0"], n, s, ss)
        o.overall = {a: load(v) for a, v in j["overall"].items()}
        o.by_ctx = {c: {a: load(v) for a, v in d.items()} for c, d in j["by_ctx"].items()}
        o.obs = [tuple(x) for x in j["obs"]]
        return o


class FactorBandit:
    """Stage 1: one bandit per factor (D18)."""

    stage = 1

    def __init__(self, levels: dict[str, list[str]], base_cell: dict | None = None,
                 prior: dict | None = None, min_ctx_obs: int = 10, seed: int = 0):
        self.levels = levels
        self.base_cell = dict(base_cell or {})
        self.arms = {f: _ArmSet(lv, prior, min_ctx_obs) for f, lv in levels.items()}
        self.rng = np.random.default_rng(seed)
        self.frozen = False

    def choose(self, ctx, greedy: bool | None = None) -> dict:
        g = self.frozen if greedy is None else greedy
        ck = ctx_key(ctx)
        cell = dict(self.base_cell)
        cell.update({f: a.choose(ck, self.rng, greedy=g) for f, a in self.arms.items()})
        return cell

    def update(self, ctx, cell: dict, r: float):
        if self.frozen:
            return
        ck = ctx_key(ctx)
        for f, a in self.arms.items():
            a.update(ck, cell[f], r)

    def best_cell(self) -> dict:
        cell = dict(self.base_cell)
        for f, a in self.arms.items():
            m = a.means()
            cell[f] = max(m, key=m.get)
        return cell

    def ranking(self, n_boot: int = 1000, seed: int = 0) -> list[dict]:
        """Factors ranked by the gap between best and worst level mean, with bootstrap CIs."""
        rng = np.random.default_rng(seed)
        out = []
        for f, a in self.arms.items():
            m = a.means()
            gap = max(m.values()) - min(m.values())
            obs = np.array([(a.arms.index(arm), r) for _, arm, r in a.obs]) if a.obs else None
            boots = []
            if obs is not None and len(obs) > 1:
                for _ in range(n_boot):
                    s = obs[rng.integers(0, len(obs), len(obs))]
                    means = [s[s[:, 0] == i, 1].mean() for i in range(len(a.arms))
                             if (s[:, 0] == i).any()]
                    if len(means) >= 2:
                        boots.append(max(means) - min(means))
            lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
            out.append({"factor": f, "gap": gap, "ci_lo": float(lo), "ci_hi": float(hi),
                        "best": max(m, key=m.get), "worst": min(m, key=m.get),
                        "means": m, "counts": a.counts()})
        return sorted(out, key=lambda d: -d["gap"])

    def to_json(self):
        return {"stage": 1, "levels": self.levels, "base_cell": self.base_cell,
                "frozen": self.frozen, "arms": {f: a.to_json() for f, a in self.arms.items()}}

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.to_json()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, seed: int = 0):
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        o = cls(j["levels"], j["base_cell"], seed=seed)
        o.arms = {f: _ArmSet.from_json(v) for f, v in j["arms"].items()}
        o.frozen = j["frozen"]
        return o


class JointBandit:
    """Stage 2: one bandit over joint cells of the top factors (D18)."""

    stage = 2

    def __init__(self, levels: dict[str, list[str]], base_cell: dict, prior: dict | None = None,
                 min_ctx_obs: int = 10, seed: int = 0):
        self.levels = levels
        self.factors = list(levels)
        self.base_cell = dict(base_cell)
        self.cell_ids = ["|".join(c) for c in itertools.product(*levels.values())]
        self.arms = _ArmSet(self.cell_ids, prior, min_ctx_obs)
        self.rng = np.random.default_rng(seed)
        self.frozen = False

    def _cell(self, cid: str) -> dict:
        return {**self.base_cell, **dict(zip(self.factors, cid.split("|")))}

    def _cid(self, cell: dict) -> str:
        return "|".join(cell[f] for f in self.factors)

    def choose(self, ctx, greedy: bool | None = None) -> dict:
        g = self.frozen if greedy is None else greedy
        return self._cell(self.arms.choose(ctx_key(ctx), self.rng, greedy=g))

    def update(self, ctx, cell, r):
        if not self.frozen:
            self.arms.update(ctx_key(ctx), self._cid(cell), r)

    def best_cell(self) -> dict:
        m = self.arms.means()
        return self._cell(max(m, key=m.get))

    def interaction_test(self, n_boot: int = 1000, seed: int = 0) -> dict:
        """Compare observed cell means with an additive (main effects only) least-squares fit.
        Returns per-cell interaction terms (cell mean - additive prediction) with bootstrap CIs
        and the bootstrap distribution of the interaction sum of squares."""
        rng = np.random.default_rng(seed)
        obs = self.arms.obs
        if not obs:
            return {}
        cids = [c for _, c, _ in obs]
        y = np.array([r for *_, r in obs])
        X = self._design(cids)

        def fit(idx):
            Xb, yb = X[idx], y[idx]
            beta, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
            terms = {}
            for cid in self.cell_ids:
                m = np.array([cids[i] == cid for i in idx])
                if m.any():
                    terms[cid] = float(yb[m].mean() - self._design([cid])[0] @ beta)
            return terms

        base = fit(np.arange(len(y)))
        boots = [fit(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
        res = {}
        for cid, v in base.items():
            bs = [b[cid] for b in boots if cid in b]
            lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
            res[cid] = {"interaction": v, "ci_lo": float(lo), "ci_hi": float(hi),
                        "n": int(sum(c == cid for c in cids)),
                        "excludes_zero": bool(lo > 0 or hi < 0)}
        ss = [sum(v ** 2 for v in b.values()) for b in boots]
        return {"cells": res, "interaction_ss": sum(v ** 2 for v in base.values()),
                "interaction_ss_ci": [float(x) for x in np.percentile(ss, [2.5, 97.5])],
                "n_cells_excluding_zero": sum(r["excludes_zero"] for r in res.values())}

    def _design(self, cids):
        cols = [(f, lv) for f in self.factors for lv in self.levels[f][1:]]
        X = np.zeros((len(cids), 1 + len(cols)))
        X[:, 0] = 1
        for i, cid in enumerate(cids):
            cell = dict(zip(self.factors, cid.split("|")))
            for j, (f, lv) in enumerate(cols):
                X[i, 1 + j] = cell[f] == lv
        return X

    def to_json(self):
        return {"stage": 2, "levels": self.levels, "base_cell": self.base_cell,
                "frozen": self.frozen, "arms": self.arms.to_json()}

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.to_json()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, seed: int = 0):
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        o = cls(j["levels"], j["base_cell"], seed=seed)
        o.arms = _ArmSet.from_json(j["arms"])
        o.frozen = j["frozen"]
        return o


def load_bandit(path: Path, seed: int = 0):
    stage = json.loads(Path(path).read_text(encoding="utf-8"))["stage"]
    return (FactorBandit if stage == 1 else JointBandit).load(path, seed)
