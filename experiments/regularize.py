"""Regularization variants for tiny-sample robustness.

Run: python3 -I experiments/regularize.py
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
    CLASSES,
    CELLS,
    SLOPE_STEP,
    bucket,
    byte_q,
    unit,
    fit_hybrid,
    score_hybrid,
)


def class_regressions(samples):
    stats = [[0.0] * 5 for _ in range(CLASSES)]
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
        total += target
        count += 1
    global_mean = total / count
    lines = []
    for cls in range(CLASSES):
        n, su, sy, suu, suy = stats[cls]
        if n >= 2.0:
            denom = n * suu - su * su
            slope = 0.0 if abs(denom) < 1e-9 else (n * suy - su * sy) / denom
            intercept = (sy - slope * su) / n
        else:
            slope = 0.0
            intercept = global_mean
        slope = max(-1.2, min(1.2, slope))
        lines.append((intercept, slope))
    return lines


def bucket_stats(samples):
    sums = [[0.0] * CELLS for _ in range(CLASSES)]
    seen = [[0] * CELLS for _ in range(CLASSES)]
    for item in samples:
        cls = int(item["c"])
        b = bucket(float(item["v"]))
        sums[cls][b] += float(item["y"])
        seen[cls][b] += 1
    return sums, seen


def pav(levels, weights):
    """Weighted isotonic regression, non-decreasing. Returns fused levels."""
    blocks_v = []
    blocks_w = []
    for v, w in zip(levels, weights):
        blocks_v.append(v)
        blocks_w.append(w)
        while len(blocks_v) >= 2 and blocks_v[-2] > blocks_v[-1]:
            w2, w1 = blocks_w[-2], blocks_w[-1]
            fused = (blocks_v[-2] * w2 + blocks_v[-1] * w1) / (w2 + w1)
            blocks_v[-2:] = [fused]
            blocks_w[-2:] = [w2 + w1]
    # expand back to per-cell levels
    out = []
    # need block boundaries; recompute with boundary tracking
    return blocks_v, blocks_w


def pav_expand(levels, weights):
    blocks_v, blocks_w, blocks_len = [], [], []
    for v, w in zip(levels, weights):
        blocks_v.append(v)
        blocks_w.append(w)
        blocks_len.append(1)
        while len(blocks_v) >= 2 and blocks_v[-2] > blocks_v[-1]:
            w2, w1 = blocks_w[-2], blocks_w[-1]
            fused = (blocks_v[-2] * w2 + blocks_v[-1] * w1) / (w2 + w1)
            blocks_v[-2:] = [fused]
            blocks_w[-2:] = [w2 + w1]
            blocks_len[-2:] = [blocks_len[-2] + blocks_len[-1]]
    out = []
    for v, length in zip(blocks_v, blocks_len):
        out.extend([v] * length)
    return out


def build_table(samples, mode, shrink_k=4.0, empty_pseudo=1.0):
    lines = class_regressions(samples)
    sums, seen = bucket_stats(samples)
    table = []
    for cls in range(CLASSES):
        intercept, slope = lines[cls]
        raw_levels = []
        weights = []
        for b in range(CELLS):
            v_mid = (b + 0.5) / CELLS
            lin = intercept + slope * (v_mid - 0.5)
            n_b = seen[cls][b]
            if n_b:
                mean_b = sums[cls][b] / n_b
                if mode in ("shrink", "shrink_iso"):
                    level = (n_b * mean_b + shrink_k * lin) / (n_b + shrink_k)
                    w = float(n_b + shrink_k)
                else:
                    level = mean_b
                    w = float(n_b)
            else:
                level = lin
                w = empty_pseudo if mode in ("iso", "shrink_iso") else 0.0
            raw_levels.append(level)
            weights.append(w if w > 0 else 1e-9)
        if mode in ("iso", "shrink_iso"):
            levels = pav_expand(raw_levels, weights)
        else:
            levels = raw_levels
        table.append([byte_q(v) for v in levels])
    return table, lines


def make_fit(mode, **kw):
    def fit_fn(samples):
        table, lines = build_table(samples, mode, **kw)
        params = [(byte_q(i), int(round(s * SLOPE_STEP))) for i, s in lines]
        return {"params": params, "table": table, "cells": CELLS}
    return fit_fn


CANDIDATES = {
    "C_hybrid": (fit_hybrid, score_hybrid),
    "D_iso": (make_fit("iso"), score_hybrid),
    "E_shrink": (make_fit("shrink", shrink_k=4.0), score_hybrid),
    "F_shrink_iso": (make_fit("shrink_iso", shrink_k=4.0), score_hybrid),
}

SCENARIOS = [
    ("bench_small", dict(seed=7, count=64, probes=120)),
    ("bench_large", dict(seed=7, count=1600, probes=300)),
    ("t151", dict(seed=151, count=280, probes=220)),
    ("t252", dict(seed=252, count=300, probes=200)),
    ("t353", dict(seed=353)),
    ("t454", dict(seed=454, count=640, probes=320)),
    ("t555", dict(seed=555, count=340, probes=220)),
    ("tiny_36", dict(seed=11, count=36, probes=200)),
    ("tiny_24", dict(seed=12, count=24, probes=200)),
    ("noise_hi", dict(seed=24, count=300, probes=250, noise=0.06)),
]


def stress(fit_fn, rounds=400):
    rng = random.Random(20261209)
    counts = [24, 32, 36, 48, 64, 100, 200, 280, 300, 340, 640, 1000, 1600, 3200]
    noises = [0.01, 0.02, 0.04, 0.06, 0.09]
    shifts = [-0.10, 0.0, 0.15, 0.25]
    worst = 1.0
    worst_opts = None
    fails = 0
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
        if q < worst:
            worst, worst_opts = q, opts
        if q < WL.QUALITY_MIN:
            fails += 1
    return worst, worst_opts, fails


def main():
    print("%-14s" % "scenario" + "".join("%-16s" % n for n in CANDIDATES))
    for label, options in SCENARIOS:
        wl = WL.make_workload(**options)
        row = "%-14s" % label
        for name, (fit_fn, score_fn) in CANDIDATES.items():
            q = WL.quality_of(score_fn(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
            row += "%-16.4f" % q
        print(row)
    print()
    for name, (fit_fn, _) in CANDIDATES.items():
        worst, opts, fails = stress(fit_fn)
        print("%-14s stress worst=%.4f fails=%d opts=%s" % (name, worst, fails, opts))


if __name__ == "__main__":
    main()
