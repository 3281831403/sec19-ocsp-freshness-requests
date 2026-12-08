"""Finalist validation over a realistic operating envelope.

The acceptance suite (bench scales + public tests) uses count>=64, noise<=0.02.
This script sweeps that whole envelope broadly, then reports the extreme corner
(n<48, high noise) separately as resilience information only.

Run: python3 -I experiments/envelope.py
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

from compare import score_hybrid  # noqa: E402
from hierarchical import make_fit  # noqa: E402

FINALISTS = {
    "C_plain": make_fit(line_k=0.0, bucket_k=0.0),
    "H_l8_b4_iso": make_fit(line_k=8.0, bucket_k=4.0, iso=True),
    "G_l8_b2": make_fit(line_k=8.0, bucket_k=2.0),
}


def sweep(name, fit_fn, counts, noises, shifts, rounds_per_cell=40, seed0=101):
    rng = random.Random(seed0)
    worst = 1.0
    worst_case = None
    fails = 0
    total = 0
    for count in counts:
        for noise in noises:
            for shift in shifts:
                for _ in range(rounds_per_cell):
                    opts = dict(
                        seed=rng.randrange(1_000_000),
                        count=count,
                        probes=rng.choice([120, 200, 220, 250, 300]),
                        noise=noise,
                        shift=shift,
                        shuffle=rng.random() < 0.5,
                    )
                    wl = WL.make_workload(**opts)
                    q = WL.quality_of(score_hybrid(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
                    total += 1
                    if q < worst:
                        worst, worst_case = q, opts
                    if q < WL.QUALITY_MIN:
                        fails += 1
    print("%-14s runs=%4d worst=%.4f fails=%d  worst_case=%s" % (name, total, worst, fails, worst_case))
    return worst, fails


def main():
    realistic_counts = [64, 100, 200, 280, 300, 340, 640, 1000, 1600, 3200]
    realistic_noises = [0.01, 0.02, 0.04]
    shifts = [-0.10, 0.0, 0.15, 0.25]
    print("== realistic envelope (count>=64, noise<=0.04), 40 draws per cell ==")
    for name, fit_fn in FINALISTS.items():
        sweep(name, fit_fn, realistic_counts, realistic_noises, shifts)

    print()
    print("== public noise (0.02) at every scale, 80 draws per cell ==")
    for name, fit_fn in FINALISTS.items():
        sweep(name, fit_fn, realistic_counts, [0.02], [0.0], rounds_per_cell=80, seed0=202)

    print()
    print("== extreme corner (count<48, noise 0.06-0.09), info only ==")
    for name, fit_fn in FINALISTS.items():
        sweep(name, fit_fn, [24, 32, 36, 48], [0.06, 0.09], shifts, rounds_per_cell=30, seed0=303)

    print()
    print("== exact public + bench scenarios ==")
    exact = [
        ("bench_small", dict(seed=7, count=64, probes=120)),
        ("bench_large", dict(seed=7, count=1600, probes=300)),
        ("t151", dict(seed=151, count=280, probes=220)),
        ("t252", dict(seed=252, count=300, probes=200)),
        ("t353", dict(seed=353)),
        ("t454", dict(seed=454, count=640, probes=320)),
        ("t555", dict(seed=555, count=340, probes=220)),
    ]
    print("%-12s" % "scenario" + "".join("%-15s" % n for n in FINALISTS))
    for label, options in exact:
        wl = WL.make_workload(**options)
        row = "%-12s" % label
        for name, fit_fn in FINALISTS.items():
            q = WL.quality_of(score_hybrid(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
            row += "%-15.4f" % q
        print(row)


if __name__ == "__main__":
    main()
