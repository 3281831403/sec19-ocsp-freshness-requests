"""Precision tweaks within the unchanged 47-byte layout.

K: slope step (bytes per unit slope). W: table-value unit denominator.
Layout, header, magic, and byte counts stay identical; only constants change.

Run: python3 -I experiments/precision.py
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

from compare import CLASSES, CELLS, bucket, unit  # noqa: E402


def make_model(slope_step, table_scale, clamp_slope=1.2):
    """table_scale=255 reproduces the byte/255 encoding; larger = finer."""
    half = table_scale // 2

    def qb(v):
        return max(0, min(255, int(round(unit(v) * 255.0))))

    def qt(v):
        return max(0, min(255, int(round(unit(v) * float(table_scale)))))

    def fit_fn(samples):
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
        global_mean = total / count
        params, lin = [], []
        for cls in range(CLASSES):
            n, su, sy, suu, suy = stats[cls]
            if n >= 2.0:
                denom = n * suu - su * su
                slope = 0.0 if abs(denom) < 1e-9 else (n * suy - su * sy) / denom
                intercept = (sy - slope * su) / n
            else:
                slope, intercept = 0.0, global_mean
            slope = max(-clamp_slope, min(clamp_slope, slope))
            qi, qs = qb(intercept), int(round(slope * slope_step))
            params.append((qi, qs))
            lin.append((qi / 255.0, qs / slope_step))
        table = []
        for cls in range(CLASSES):
            row = []
            for b in range(CELLS):
                if seen[cls][b]:
                    row.append(qt(sums[cls][b] / seen[cls][b]))
                else:
                    v_mid = (b + 0.5) / CELLS
                    intercept, slope = lin[cls]
                    row.append(qt(intercept + slope * (v_mid - 0.5)))
            table.append(row)
        return {"params": params, "table": table, "cells": CELLS}

    def score_fn(model, queries):
        out = []
        inv = 1.0 / table_scale
        for q in queries:
            cls = int(q["c"])
            value = float(q["v"])
            out.append(unit(model["table"][cls][bucket(value)] * inv))
        return out

    return fit_fn, score_fn


SCENARIOS = [
    ("bench_small", dict(seed=7, count=64, probes=120)),
    ("bench_large", dict(seed=7, count=1600, probes=300)),
    ("t151", dict(seed=151, count=280, probes=220)),
    ("t252", dict(seed=252, count=300, probes=200)),
    ("t353", dict(seed=353)),
    ("t454", dict(seed=454, count=640, probes=320)),
    ("t555", dict(seed=555, count=340, probes=220)),
]

CONFIGS = {
    "base_K50": (50.0, 255),
    "K40": (40.0, 255),
    "K64": (64.0, 255),
    "K80": (80.0, 255),
    "K100": (100.0, 255),
    "K127": (127.0, 255),
}


def stress(slope_step, table_scale, rounds=300, seed0=20261209):
    fit_fn, score_fn = make_model(slope_step, table_scale)
    rng = random.Random(seed0)
    counts = [24, 32, 36, 48, 64, 100, 200, 280, 300, 340, 640, 1000, 1600, 3200]
    noises = [0.01, 0.02, 0.04, 0.06, 0.09]
    shifts = [-0.10, 0.0, 0.15, 0.25]
    worst, fails = 1.0, 0
    for _ in range(rounds):
        opts = dict(seed=rng.randrange(10_000), count=rng.choice(counts),
                    probes=rng.choice([120, 200, 220, 250, 300, 400]),
                    noise=rng.choice(noises), shift=rng.choice(shifts),
                    shuffle=rng.random() < 0.5)
        wl = WL.make_workload(**opts)
        q = WL.quality_of(score_fn(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
        worst = min(worst, q)
        if q < WL.QUALITY_MIN:
            fails += 1
    return worst, fails


def main():
    print("%-12s" % "scenario" + "".join("%-16s" % n for n in CONFIGS))
    models = {n: make_model(k, w) for n, (k, w) in CONFIGS.items()}
    for label, options in SCENARIOS:
        wl = WL.make_workload(**options)
        row = "%-12s" % label
        for name, (fit_fn, score_fn) in models.items():
            q = WL.quality_of(score_fn(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
            row += "%-16.4f" % q
        print(row)
    print()
    print("%-16s %8s %8s" % ("config", "worst", "fails"))
    for name, (k, w) in CONFIGS.items():
        worst, fails = stress(k, w)
        print("%-16s %8.4f %8d" % (name, worst, fails))


if __name__ == "__main__":
    main()
