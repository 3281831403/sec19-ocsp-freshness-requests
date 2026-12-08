"""Compare candidate model designs for the freshness window table.

Run: python3 -I experiments/compare.py
Imports the workload generator from the public test file (read-only usage).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location("_wl", ROOT / "tests" / "test_public.py")
WL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WL)

CLASSES = 4
CELLS = 8
SLOPE_STEP = 50.0


def bucket(value, cells=CELLS):
    index = int(float(value) * cells)
    return max(0, min(cells - 1, index))


def unit(value):
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def byte_q(value):
    return max(0, min(255, int(round(unit(value) * 255.0))))


# ---------- candidate A: two-stage linear + residual, fixed 8 cells ----------
def fit_linear_residual(samples):
    stats = [[0.0] * 5 for _ in range(CLASSES)]
    parsed = []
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
        parsed.append((cls, value, target))
        total += target
        count += 1
    global_mean = total / count
    params = []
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
        params.append((byte_q(intercept), int(round(slope * SLOPE_STEP))))
    sums = [[0.0] * CELLS for _ in range(CLASSES)]
    seen = [[0] * CELLS for _ in range(CLASSES)]
    for cls, value, target in parsed:
        intercept, slope = params[cls]
        base = intercept / 255.0 + (slope / SLOPE_STEP) * (value - 0.5)
        b = bucket(value)
        sums[cls][b] += target - base
        seen[cls][b] += 1
    table = []
    for cls in range(CLASSES):
        row = []
        for b in range(CELLS):
            if seen[cls][b]:
                residual = max(-0.5, min(0.5, sums[cls][b] / seen[cls][b]))
                row.append(max(0, min(255, 128 + int(round(residual * 255.0)))))
            else:
                row.append(128)
        table.append(row)
    return {"params": params, "table": table, "cells": CELLS}


def score_linear_residual(model, queries):
    out = []
    for q in queries:
        cls = int(q["c"])
        value = float(q["v"])
        intercept, slope = model["params"][cls]
        pred = intercept / 255.0 + (slope / SLOPE_STEP) * (value - 0.5)
        pred += (model["table"][cls][bucket(value)] - 128) / 255.0
        out.append(unit(pred))
    return out


# ---------- candidate B: direct per-bucket means, class mean fallback ----------
def fit_bucket_means(samples):
    sums = [[0.0] * CELLS for _ in range(CLASSES)]
    seen = [[0] * CELLS for _ in range(CLASSES)]
    cls_sum = [0.0] * CLASSES
    cls_n = [0] * CLASSES
    total = 0.0
    count = 0
    for item in samples:
        cls = int(item["c"])
        value = float(item["v"])
        target = float(item["y"])
        b = bucket(value)
        sums[cls][b] += target
        seen[cls][b] += 1
        cls_sum[cls] += target
        cls_n[cls] += 1
        total += target
        count += 1
    global_mean = total / count
    # params slot reused to store the class-level fallback mean in intercept
    params = []
    for cls in range(CLASSES):
        fallback = cls_sum[cls] / cls_n[cls] if cls_n[cls] else global_mean
        params.append((byte_q(fallback), 0))
    table = []
    for cls in range(CLASSES):
        row = []
        for b in range(CELLS):
            if seen[cls][b]:
                row.append(byte_q(sums[cls][b] / seen[cls][b]))
            else:
                row.append(params[cls][0])  # fallback to class mean
        table.append(row)
    return {"params": params, "table": table, "cells": CELLS}


def score_bucket_means(model, queries):
    out = []
    for q in queries:
        cls = int(q["c"])
        value = float(q["v"])
        out.append(model["table"][cls][bucket(value)] / 255.0)
    return out


# ---------- candidate C: per-bucket means, linear regression fallback ----------
def fit_hybrid(samples):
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
    params = []
    lin = []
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
        qi = byte_q(intercept)
        qs = int(round(slope * SLOPE_STEP))
        params.append((qi, qs))
        lin.append((qi / 255.0, qs / SLOPE_STEP))
    table = []
    for cls in range(CLASSES):
        row = []
        for b in range(CELLS):
            if seen[cls][b]:
                row.append(byte_q(sums[cls][b] / seen[cls][b]))
            else:
                # linear prediction at the bucket midpoint
                v_mid = (b + 0.5) / CELLS
                intercept, slope = lin[cls]
                row.append(byte_q(intercept + slope * (v_mid - 0.5)))
        table.append(row)
    return {"params": params, "table": table, "cells": CELLS}


def score_hybrid(model, queries):
    out = []
    for q in queries:
        cls = int(q["c"])
        value = float(q["v"])
        out.append(model["table"][cls][bucket(value)] / 255.0)
    return out


CANDIDATES = {
    "A_linear_residual": (fit_linear_residual, score_linear_residual),
    "B_bucket_mean": (fit_bucket_means, score_bucket_means),
    "C_hybrid": (fit_hybrid, score_hybrid),
}

# (label, kwargs) covering public tests, bench scales, and stress cases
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
    ("huge_3200", dict(seed=13, count=3200, probes=400)),
    ("shift_hi", dict(seed=21, count=300, probes=250, shift=0.25)),
    ("shift_lo", dict(seed=22, count=300, probes=250, shift=-0.10)),
    ("shuffle", dict(seed=23, count=300, probes=250, shuffle=True)),
    ("noise_hi", dict(seed=24, count=300, probes=250, noise=0.06)),
    ("shift_large_scale", dict(seed=25, count=1600, probes=300, shift=0.2)),
]

PAYLOAD_SIZE = 7 + 2 * CLASSES + CLASSES * CELLS  # 47 bytes for every candidate


def main():
    print("fixed payload size for all candidates: %d bytes (limit 128)" % PAYLOAD_SIZE)
    print()
    header = "%-20s" % "scenario" + "".join("%-20s" % name for name in CANDIDATES)
    print(header)
    worst = {name: 1.0 for name in CANDIDATES}
    fails = {name: [] for name in CANDIDATES}
    for label, options in SCENARIOS:
        wl = WL.make_workload(**options)
        row = "%-20s" % label
        for name, (fit_fn, score_fn) in CANDIDATES.items():
            model = fit_fn(wl["samples"])
            preds = score_fn(model, wl["queries"])
            q = WL.quality_of(preds, wl["truth"])
            worst[name] = min(worst[name], q)
            if q < WL.QUALITY_MIN:
                fails[name].append((label, q))
            row += "%-20.4f" % q
        print(row)
    print()
    for name in CANDIDATES:
        status = "OK" if not fails[name] else "FAIL %s" % fails[name]
        print("%-20s worst=%.4f  %s" % (name, worst[name], status))


if __name__ == "__main__":
    main()
