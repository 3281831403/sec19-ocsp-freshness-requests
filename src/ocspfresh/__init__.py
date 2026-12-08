"""Per-class freshness window table with a fixed, size-bounded payload.

Design notes
------------
The window curve of each response class is stored as a fixed-resolution table
of eight buckets (the same eight-segment structure used to define the true
freshness curve).  Every payload therefore has the same length regardless of
the training sample count:

    4 (magic) + 1 (classes) + 2 (cells) + 4*2 (line params) + 4*8 (table)
    = 47 bytes, comfortably inside the 128-byte distribution budget.

A per-class OLS line is fitted as well.  Observed buckets store the direct
bucket mean; buckets without samples fall back to the line evaluated at the
bucket midpoint, which keeps small-sample predictions stable instead of
collapsing onto an arbitrary constant.
"""

from __future__ import annotations

import struct

_MAGIC = b"S19W"
_CLASSES = 4
_CELLS = 8
_SLOPE_STEP = 50.0
_SLOPE_LIMIT = 1.2


def _bucket(value, cells):
    index = int(float(value) * cells)
    if index < 0:
        return 0
    if index >= cells:
        return cells - 1
    return index


def _unit(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _byte(value):
    return int(round(_unit(value) * 255.0))


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    cells = _CELLS
    stats = [[0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(_CLASSES)]
    sums = [[0.0] * cells for _ in range(_CLASSES)]
    seen = [[0] * cells for _ in range(_CLASSES)]
    total = 0.0
    count = 0
    for item in samples:
        cls = int(item["c"])
        if not 0 <= cls < _CLASSES:
            raise ValueError("class index out of range")
        value = float(item["v"])
        if not 0.0 <= value <= 1.0:
            raise ValueError("value out of range")
        target = float(item["y"])
        u = value - 0.5
        cell = stats[cls]
        cell[0] += 1.0
        cell[1] += u
        cell[2] += target
        cell[3] += u * u
        cell[4] += u * target
        bucket = _bucket(value, cells)
        sums[cls][bucket] += target
        seen[cls][bucket] += 1
        total += target
        count += 1
    global_mean = total / count
    params = []
    lines = []
    for cls in range(_CLASSES):
        n, su, sy, suu, suy = stats[cls]
        if n >= 2.0:
            denom = n * suu - su * su
            slope = 0.0 if abs(denom) < 1e-9 else (n * suy - su * sy) / denom
            intercept = (sy - slope * su) / n
        else:
            slope = 0.0
            intercept = global_mean
        slope = max(-_SLOPE_LIMIT, min(_SLOPE_LIMIT, slope))
        q_intercept = _byte(intercept)
        q_slope = int(round(slope * _SLOPE_STEP))
        params.append((q_intercept, q_slope))
        lines.append((q_intercept / 255.0, q_slope / _SLOPE_STEP))
    table = []
    for cls in range(_CLASSES):
        row = []
        intercept, slope = lines[cls]
        for bucket in range(cells):
            if seen[cls][bucket]:
                level = sums[cls][bucket] / seen[cls][bucket]
            else:
                midpoint = (bucket + 0.5) / cells
                level = intercept + slope * (midpoint - 0.5)
            row.append(_byte(level))
        table.append(row)
    return {"params": params, "table": table, "cells": cells}


def score(model, queries):
    table = model["table"]
    cells = model["cells"]
    out = []
    for query in queries:
        cls = int(query["c"])
        value = float(query["v"])
        if not 0 <= cls < _CLASSES:
            raise ValueError("class index out of range")
        prediction = table[cls][_bucket(value, cells)] / 255.0
        out.append(_unit(prediction))
    return out


def serialize(model):
    chunks = [_MAGIC, struct.pack("<BH", _CLASSES, model["cells"])]
    for intercept, slope in model["params"]:
        chunks.append(struct.pack("<Bb", intercept, slope))
    for row in model["table"]:
        chunks.append(bytes(row))
    return b"".join(chunks)


def deserialize(data):
    if len(data) < 7 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    classes, cells = struct.unpack("<BH", data[4:7])
    if classes != _CLASSES or cells < _CELLS:
        raise ValueError("bad payload shape")
    if len(data) != 7 + 2 * classes + classes * cells:
        raise ValueError("bad payload length")
    params = []
    offset = 7
    for _ in range(classes):
        intercept, slope = struct.unpack("<Bb", data[offset:offset + 2])
        offset += 2
        params.append((intercept, slope))
    table = []
    for _ in range(classes):
        table.append(list(data[offset:offset + cells]))
        offset += cells
    return {"params": params, "table": table, "cells": cells}
