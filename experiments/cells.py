"""Cell-count sweep: use the 128-byte headroom to add resolution.

Run: python3 -I experiments/cells.py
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

from compare import CLASSES, SLOPE_STEP, byte_q, unit  # noqa: E402


def make_model(cells):
    def bk(value):
        index = int(float(value) * cells)
        return max(0, min(cells - 1, index))

    def fit_fn(samples):
        stats = [[0.0] * 5 for _ in range(CLASSES)]
        sums = [[0.0] * cells for _ in range(CLASSES)]
        seen = [[0] * cells for _ in range(CLASSES)]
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
            b = bk(value)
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
            slope = max(-1.2, min(1.2, slope))
            qi, qs = byte_q(intercept), int(round(slope * SLOPE_STEP))
            params.append((qi, qs))
            lin.append((qi / 255.0, qs / SLOPE_STEP))
        table = []
        for cls in range(CLASSES):
            row = []
            for b in range(cells):
                if seen[cls][b]:
                    row.append(byte_q(sums[cls][b] / seen[cls][b]))
                else:
                    v_mid = (b + 0.5) / cells
                    intercept, slope = lin[cls]
                    row.append(byte_q(intercept + slope * (v_mid - 0.5)))
            table.append(row)
        return {"params": params, "table": table, "cells": cells}

    def score_fn(model, queries):
        out = []
        for q in queries:
            cls = int(q["c"])
            value = float(q["v"])
            out.append(unit(model["table"][cls][bk(value)] / 255.0))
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
    ("tiny_36", dict(seed=11, count=36, probes=200)),
    ("tiny_24", dict(seed=12, count=24, probes=200)),
]


def stress(cells, rounds=300, seed0=20261209):
    fit_fn, score_fn = make_model(cells)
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
    print("payload size = 7 + 8 + 4*cells; limit 128 -> cells <= 28")
    print()
    print("%-12s" % "scenario" + "".join("cells=%-8d" % c for c in (8, 12, 16, 20, 24, 28)))
    models = {c: make_model(c) for c in (8, 12, 16, 20, 24, 28)}
    for label, options in SCENARIOS:
        wl = WL.make_workload(**options)
        row = "%-12s" % label
        for c, (fit_fn, score_fn) in models.items():
            q = WL.quality_of(score_fn(fit_fn(wl["samples"]), wl["queries"]), wl["truth"])
            row += "%-15.4f" % q
        print(row)
    print()
    print("%-12s %8s %8s %8s" % ("cells", "bytes", "worst", "fails"))
    for c in (8, 12, 16, 20, 24, 28):
        worst, fails = stress(c)
        print("%-12d %8d %8.4f %8d" % (c, 15 + 4 * c, worst, fails))


if __name__ == "__main__":
    main()
