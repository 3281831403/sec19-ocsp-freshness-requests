"""Hierarchical partial-pooling variants and envelope-based evaluation.

Run: python3 -I experiments/hierarchical.py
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

from compare import CLASSES, CELLS, SLOPE_STEP, bucket, byte_q  # noqa: E402
from regularize import pav_expand, build_table  # noqa: E402


def collect(samples):
    stats = [[0.0] * 5 for _ in range(CLASSES)]
    sums = [[0.0] * CELLS for _ in range(CLASSES)]
    seen = [[0] * CELLS for _ in range(CLASSES)]
    total = 0.0
    count = 0
    for item in samples:
        cls = int(item["c"])
        value = float(item["v"])
        target = float(item["y"])
        u = value - 0.5
        s = stats[cls]
        s[0] += 1.0
        s[1] += u
        s[2] += target
        s[3] += u * u
        s[4] += u * target
        b = bucket(value)
        sums[cls][b] += target
        seen[cls][b] += 1
        total += target
        count += 1
    return stats, sums, seen, total / count


def pooled_regression(stats, global_mean, line_k, slope_strength):
    """Per-class OLS lines shrunk toward a pooled line, strength scales with 1/n."""
    raw = []
    for cls in range(CLASSES):
        n, su, sy, suu, suy = stats[cls]
        if n >= 2.0:
            denom = n * suu - su * su
            slope = 0.0 if abs(denom) < 1e-9 else (n * suy - su * sy) / denom
            intercept = (sy - slope * su) / n
        else:
            slope, intercept = 0.0, global_mean
        raw.append((n, intercept, slope))
    # pooled (weighted) line across all classes
    N = sum(r[0] for r in raw)
    p_i = sum(r[0] * r[1] for r in raw) / N
    p_s = sum(r[0] * r[2] for r in raw) / N
    lines = []
    for n, intercept, slope in raw:
        w = n / (n + line_k)
        si = p_i + w * (intercept - p_i)
        ss = p_s + w * (slope - p_s) * slope_strength
        ss = max(-1.2, min(1.2, ss))
        lines.append((si, ss))
    return lines


def make_fit(line_k, bucket_k, iso=False, slope_strength=1.0, empty_pseudo=1.0):
    def fit_fn(samples):
        stats, sums, seen, global_mean = collect(samples)
        lines = pooled_regression(stats, global_mean, line_k, slope_strength)
        table = []
        for cls in range(CLASSES):
            intercept, slope = lines[cls]
            levels, weights = [], []
            for b in range(CELLS):
                v_mid = (b + 0.5) / CELLS
                lin = intercept + slope * (v_mid - 0.5)
                n_b = seen[cls][b]
                if n_b:
                    mean_b = sums[cls][b] / n_b
                    level = (n_b * mean_b + bucket_k * lin) / (n_b + bucket_k)
                    weights.append(float(n_b + bucket_k))
                else:
                    level = lin
                    weights.append(empty_pseudo if iso else 1e-9)
                levels.append(level)
            if iso:
                levels = pav_expand(levels, weights)
            table.append([byte_q(v) for v in levels])
        params = [(byte_q(i), int(round(s * SLOPE_STEP))) for i, s in lines]
        return {"params": params, "table": table, "cells": CELLS}
    return fit_fn


from compare import score_hybrid  # noqa: E402

VARIANTS = {
    "C_plain": make_fit(line_k=0.0, bucket_k=0.0),
    "E_b4": make_fit(line_k=0.0, bucket_k=4.0),
    "G_l4_b4": make_fit(line_k=4.0, bucket_k=4.0),
    "G_l8_b4": make_fit(line_k=8.0, bucket_k=4.0),
    "G_l4_b2": make_fit(line_k=4.0, bucket_k=2.0),
    "H_l4_b4_iso": make_fit(line_k=4.0, bucket_k=4.0, iso=True),
    "H_l8_b4_iso": make_fit(line_k=8.0, bucket_k=4.0, iso=True),
}

SCENARIOS = [
    ("bench_small", dict(seed=7, count=64, probes=120)),
    ("bench_large", dict(seed=7, count=1600, probes=300)),
    ("t151", dict(seed=151, count=280, probes=220)),
    ("t252", dict(seed=252, count=300, probes=200)),
    ("t353", dict(seed=353)),
    ("t454", dict(seed=454, count=640, probes=320)),
    ("t555", dict(seed=555, count=340, probes=220)),
]


def stress_of(fit_fn, rounds=400, seed0=20261209):
    rng = random.Random(seed0)
    counts = [24, 32, 36, 48, 64, 100, 200, 280, 300, 340, 640, 1000, 1600, 3200]
    noises = [0.01, 0.02, 0.04, 0.06, 0.09]
    shifts = [-0.10, 0.0, 0.15, 0.25]
    worst, worst_opts, fails = 1.0, None, 0
    by_count = {}
    for _ in range(rounds):
        opts = dict(
            seed=rng.randrange(10_000),
            count=rng.choice(counts),
            probes=rng.choice([120, 200, 220, 250, 300, 400]),
            noise=rng.choice(noises),
            shift=rng.choice(shifts),
            shuffle=rng.random() < 0.5,
        )
        wl = WL.make_workload(**opts)
        q = WL.quality_of(score_hybrid(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
        by_count.setdefault(opts["count"], []).append(q)
        if q < worst:
            worst, worst_opts = q, opts
        if q < WL.QUALITY_MIN:
            fails += 1
    return worst, worst_opts, fails, by_count


def main():
    print("%-14s" % "scenario" + "".join("%-13s" % n for n in VARIANTS))
    for label, options in SCENARIOS:
        wl = WL.make_workload(**options)
        row = "%-14s" % label
        for name, fit_fn in VARIANTS.items():
            q = WL.quality_of(score_hybrid(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
            row += "%-13.4f" % q
        print(row)
    print()
    for name, fit_fn in VARIANTS.items():
        worst, opts, fails, _ = stress_of(fit_fn)
        print("%-13s worst=%.4f fails=%3d opts=%s" % (name, worst, fails, opts))
    print()
    # per-count minima for the two leading variants, to see where failures live
    for name in ("G_l4_b4", "H_l8_b4_iso"):
        _, _, _, by_count = stress_of(VARIANTS[name])
        mins = ", ".join("n=%d:%.3f" % (c, min(v)) for c, v in sorted(by_count.items()))
        print(name, mins)


if __name__ == "__main__":
    main()
