"""Measure the noise floor and sweep shrinkage strength.

Run: python3 -I experiments/sweep.py
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

spec = importlib.util.spec_from_file_location("_wl", ROOT / "tests" / "test_public.py")
WL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WL)

from regularize import build_table, stress  # noqa: E402
from compare import score_hybrid, SLOPE_STEP, byte_q  # noqa: E402


def fit_with_k(mode, k, empty_pseudo=1.0):
    def fit_fn(samples):
        table, lines = build_table(samples, mode, shrink_k=k, empty_pseudo=empty_pseudo)
        params = [(byte_q(i), int(round(s * SLOPE_STEP))) for i, s in lines]
        return {"params": params, "table": table, "cells": 8}
    return fit_fn


def ceiling_for(opts, train_count=20000):
    """Train on a huge independent draw, evaluate on the small workload's queries."""
    wl = WL.make_workload(**opts)
    train_opts = dict(opts)
    train_opts["count"] = train_count
    train_opts["seed"] = opts["seed"] + 7_000_000
    train = WL.make_workload(**train_opts)
    fit = fit_with_k("shrink", 0.0)
    model = fit(train["samples"])
    q = WL.quality_of(score_hybrid(model, wl["queries"]), wl["truth"])
    return q


def main():
    rng = random.Random(20261209)
    # 1) ceilings for the previously failing envelope
    print("== ceilings (20k training samples, same query draw) ==")
    for noise, shift, count in [(0.06, 0.0, 24), (0.06, 0.25, 32), (0.09, 0.0, 32),
                                (0.02, 0.0, 64), (0.02, 0.0, 280)]:
        opts = dict(seed=9231, count=count, probes=220, noise=noise, shift=shift, shuffle=True)
        print("noise=%.2f shift=%.2f n=%d ceiling=%.4f" % (noise, shift, count, ceiling_for(opts)))

    # 2) shrink-k sweep on the stress envelope
    print()
    print("== shrink_k sweep (400 stress runs each) ==")
    for k in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
        fit_fn = fit_with_k("shrink", k)
        worst, opts, fails = stress(fit_fn)
        print("k=%5.1f  worst=%.4f fails=%d" % (k, worst, fails))

    print()
    print("== shrink+isotonic k sweep ==")
    for k in [0.0, 2.0, 4.0, 8.0, 16.0]:
        def fit_fn(samples, k=k):
            table, lines = build_table(samples, "shrink_iso", shrink_k=k)
            params = [(byte_q(i), int(round(s * SLOPE_STEP))) for i, s in lines]
            return {"params": params, "table": table, "cells": 8}
        worst, opts, fails = stress(fit_fn)
        print("k=%5.1f  worst=%.4f fails=%d" % (k, worst, fails))

    # 3) detailed look at the hardest fixed case across k
    print()
    print("== hardest case detail: seed=9231 count=24 noise=0.06 ==")
    opts = dict(seed=9231, count=24, probes=220, noise=0.06, shift=0.0, shuffle=True)
    wl = WL.make_workload(**opts)
    for k in [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]:
        model = fit_with_k("shrink", k)(wl["samples"])
        q = WL.quality_of(score_hybrid(model, wl["queries"]), wl["truth"])
        print("k=%5.1f q=%.4f" % (k, q))


if __name__ == "__main__":
    main()
