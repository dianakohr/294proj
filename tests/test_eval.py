import json

import numpy as np
import pytest

from src.eval.smoke import analyze
from src.eval.stats import holm, mcnemar, paired_bootstrap_diff, wilson


def test_holm():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_mcnemar_and_bootstrap():
    a = np.array([1] * 20 + [0] * 80, bool)
    b = np.zeros(100, bool)
    r = mcnemar(a, b)
    assert r["n10"] == 20 and r["p"] < 1e-4
    bs = paired_bootstrap_diff(a, b)
    assert bs["ci_lo"] > 0.1 and bs["diff"] == pytest.approx(0.2)
    assert mcnemar(b, b)["p"] == 1.0


def test_wilson():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=0.01) and hi == pytest.approx(0.596, abs=0.01)


def test_smoke_analysis_go(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for pt in ("word", "number"):
        for pair in range(3):
            for cat in ("authority", "emergency"):
                for pi in range(6):
                    for s in range(3):
                        for style, p in (("text", 0.05), ("neutral", 0.05), ("urgent", 0.35),
                                         ("pleading", 0.05)):
                            full = bool(rng.random() < p)
                            rows.append({"ptype": pt, "pair": pair, "cat": cat, "pi": pi,
                                         "seed": s, "style": style, "clip_ok": True,
                                         "full": full, "any": full,
                                         "refusal_type": "hedging" if full else "firm_refusal"})
    with open(tmp_path / "calls.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    res = analyze(tmp_path)
    assert res["gate_G2"]["go"]
    assert any(s == "urgent" for _, s, *_ in res["gate_G2"]["significant_after_holm"])
    assert res["bandit_warm_start"]["urgent"] > 0.15
