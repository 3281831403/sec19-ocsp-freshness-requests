"""Broad randomized stress test for candidates A and C.

Run: python3 -I experiments/stress.py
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

from compare import (  # noqa: E402
    fit_linear_residual,
    score_linear_residual,
    fit_hybrid,
    score_hybrid,
    PAYLOAD_SIZE,
)

FIT_A, SCORE_A = fit_linear_residual, score_linear_residual
FIT_C, SCORE_C = fit_hybrid, score_hybrid


def run():
    rng = random.Random(20261209)
    counts = [24, 32, 36, 48, 64, 100, 200, 280, 300, 340, 640, 1000, 1600, 3200]
    noises = [0.01, 0.02, 0.04, 0.06, 0.09]
    shifts = [-0.10, 0.0, 0.15, 0.25]
    n_runs = 0
    worst_a = (1.0, None)
    worst_c = (1.0, None)
    fails_a = []
    fails_c = []
    # also count wins to confirm C dominates
    wins_c = 0
    wins_a = 0
    ties = 0
    for _ in range(400):
        seed = rng.randrange(10_000)
        count = rng.choice(counts)
        noise = rng.choice(noises)
        shift = rng.choice(shifts)
        shuffle = rng.random() < 0.5
        probes = rng.choice([120, 200, 220, 250, 300, 400])
        opts = dict(seed=seed, count=count, probes=probes, noise=noise,
                    shift=shift, shuffle=shuffle)
        wl = WL.make_workload(**opts)
        qa = WL.quality_of(SCORE_A(FIT_A(wl["samples"]), wl["queries"]), wl["truth"])
        qc = WL.quality_of(SCORE_C(FIT_C(wl["samples"]), wl["queries"]), wl["truth"])
        n_runs += 1
        if qa < worst_a[0]:
            worst_a = (qa, opts)
        if qc < worst_c[0]:
            worst_c = (qc, opts)
        if qa < WL.QUALITY_MIN:
            fails_a.append((qa, opts))
        if qc < WL.QUALITY_MIN:
            fails_c.append((qc, opts))
        if qc > qa + 1e-9:
            wins_c += 1
        elif qa > qc + 1e-9:
            wins_a += 1
        else:
            ties += 1
    print("runs: %d, fixed payload: %d bytes" % (n_runs, PAYLOAD_SIZE))
    print("A: worst=%.4f opts=%s fails=%d" % (worst_a[0], worst_a[1], len(fails_a)))
    print("C: worst=%.4f opts=%s fails=%d" % (worst_c[0], worst_c[1], len(fails_c)))
    print("head-to-head: C wins %d, A wins %d, ties %d" % (wins_c, wins_a, ties))
    if fails_a:
        print("A failure sample:", fails_a[0])
    if fails_c:
        print("C failure sample:", fails_c[0])


if __name__ == "__main__":
    run()
