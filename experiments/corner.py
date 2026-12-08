"""Targeted sweep at the extreme corner, plus regression guard on normal cases.

Run: python3 -I experiments/corner.py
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
from hierarchical import make_fit, stress_of  # noqa: E402

NORMAL = [
    ("bench_small", dict(seed=7, count=64, probes=120)),
    ("bench_large", dict(seed=7, count=1600, probes=300)),
    ("t151", dict(seed=151, count=280, probes=220)),
    ("t252", dict(seed=252, count=300, probes=200)),
    ("t353", dict(seed=353)),
    ("t454", dict(seed=454, count=640, probes=320)),
    ("t555", dict(seed=555, count=340, probes=220)),
]


def eval_normal(fit_fn):
    out = []
    for label, options in NORMAL:
        wl = WL.make_workload(**options)
        q = WL.quality_of(score_hybrid(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
        out.append((label, q))
    return out


def corner_grid(rounds=300):
    """Only the extreme corner: tiny counts, high noise."""
    rng = random.Random(777)
    counts = [24, 32, 36, 48]
    noises = [0.06, 0.09]
    shifts = [0.0, 0.15, 0.25]
    cases = []
    for _ in range(rounds):
        cases.append(dict(
            seed=rng.randrange(10_000),
            count=rng.choice(counts),
            probes=rng.choice([120, 200, 220]),
            noise=rng.choice(noises),
            shift=rng.choice(shifts),
            shuffle=rng.random() < 0.5,
        ))
    return cases


def main():
    cases = corner_grid()
    print("== corner sweep (300 extreme cases) vs normal-case floor ==")
    print("%-22s %8s %6s %10s" % ("variant", "corner_min", "fails", "normal_min"))
    best = None
    for line_k in [4.0, 8.0, 12.0, 16.0, 24.0, 32.0]:
        for bucket_k in [2.0, 4.0, 8.0]:
            for iso in (False, True):
                name = "lk%s_bk%s%s" % (line_k, bucket_k, "_iso" if iso else "")
                fit_fn = make_fit(line_k=line_k, bucket_k=bucket_k, iso=iso)
                qs = []
                fails = 0
                for opts in cases:
                    wl = WL.make_workload(**opts)
                    q = WL.quality_of(score_hybrid(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
                    qs.append(q)
                    if q < WL.QUALITY_MIN:
                        fails += 1
                normal = min(q for _, q in eval_normal(fit_fn))
                cmin = min(qs)
                print("%-22s %8.4f %6d %10.4f" % (name, cmin, fails, normal))
                if best is None or (fails, -cmin) < (best[0], -best[1]):
                    best = (fails, cmin, name)
    print()
    print("best corner result:", best)

    # full stress on the top pick
    print()
    print("== full 400-run stress for a few finalists ==")
    for line_k, bucket_k, iso in [(8.0, 4.0, True), (16.0, 4.0, True),
                                  (16.0, 8.0, False), (32.0, 4.0, True)]:
        fit_fn = make_fit(line_k=line_k, bucket_k=bucket_k, iso=iso)
        worst, opts, fails, _ = stress_of(fit_fn)
        normal = min(q for _, q in eval_normal(fit_fn))
        print("lk=%4.0f bk=%3.0f iso=%-5s worst=%.4f fails=%d normal_min=%.4f"
              % (line_k, bucket_k, iso, worst, fails, normal))


if __name__ == "__main__":
    main()
