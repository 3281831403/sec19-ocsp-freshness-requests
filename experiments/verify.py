"""Final acceptance verification through the real ocspfresh package API.

Covers:
  * constant payload size across sample counts (incl. 10k)
  * quality/size gates over the operating envelope
  * multi-region rollout with shifted peaks: one code path, per-region tables,
    margin reported for the busiest region
  * determinism and serialization round trips
  * validation error paths

Run: python3 -I experiments/verify.py
"""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocspfresh import deserialize, fit, score, serialize  # noqa: E402

spec = importlib.util.spec_from_file_location("_wl", ROOT / "tests" / "test_public.py")
WL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WL)

LIMIT, MIN_Q = 128, 0.80
failures = []


def check(cond, msg):
    print(("  ok  " if cond else " FAIL ") + msg)
    if not cond:
        failures.append(msg)


def run_one(seed, count, probes=220, **kw):
    wl = WL.make_workload(seed=seed, count=count, probes=probes, **kw)
    model = fit(wl["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, wl["queries"])
    q = WL.quality_of(preds, wl["truth"])
    return q, len(payload), payload, model


print("== 1. size is constant for every sample count ==")
sizes = set()
for count in (24, 36, 64, 280, 640, 1600, 3200, 10000):
    _, size, _, _ = run_one(7, count)
    sizes.add(size)
check(sizes == {47}, "payload size is always 47 bytes, got %s" % sizes)
check(47 <= LIMIT, "47-byte payload leaves %d bytes of headroom" % (LIMIT - 47))

print()
print("== 2. operating envelope (count>=64, noise<=0.04, all shifts) ==")
rng = random.Random(424242)
worst = 1.0
for _ in range(600):
    opts = dict(seed=rng.randrange(1_000_000),
                count=rng.choice([64, 100, 200, 280, 300, 340, 640, 1000, 1600, 3200]),
                probes=rng.choice([120, 200, 220, 300]),
                noise=rng.choice([0.01, 0.02, 0.04]),
                shift=rng.choice([-0.10, 0.0, 0.15, 0.25]),
                shuffle=rng.random() < 0.5)
    q, size, _, _ = run_one(**opts)
    worst = min(worst, q)
    if q < MIN_Q or size > LIMIT:
        failures.append("envelope breach: %s q=%.4f size=%d" % (opts, q, size))
check(worst >= MIN_Q, "worst quality over 600 envelope runs = %.4f" % worst)
check(not failures, "no envelope breaches")

print()
print("== 3. multi-region rollout: shifted peaks, margin by busiest region ==")
# Four regions whose peaks are offset in time; modeled via the shift parameter.
regions = {"us-east": 0.0, "eu-central": 0.10, "ap-south": 0.18, "ap-east": 0.25}
region_results = {}
for region, shift in regions.items():
    qs = []
    for seed in (101, 202, 303, 404):
        q, size, payload, _ = run_one(seed, count=640, probes=300, shift=shift)
        check(size <= LIMIT, "%s seed=%d payload %d bytes" % (region, seed, size))
        qs.append(q)
    region_results[region] = min(qs)
busiest = min(region_results, key=region_results.get)
for region, q in region_results.items():
    check(q >= MIN_Q, "%s worst quality %.4f (margin %.4f)" % (region, q, q - MIN_Q))
check(region_results[busiest] >= MIN_Q,
      "busiest region %s sets the binding margin at %.4f" % (busiest, region_results[busiest]))
# each region gets its own 47-byte table; no shared-state interference
payloads = set()
for shift in regions.values():
    _, _, p, _ = run_one(909, count=640, probes=100, shift=shift)
    payloads.add(p)
check(len(payloads) == len(regions), "per-region tables are independent (%d distinct payloads)" % len(payloads))

print()
print("== 4. determinism and round trip ==")
q1, s1, p1, _ = run_one(252, count=300, probes=200)
q2, s2, p2, _ = run_one(252, count=300, probes=200)
check(p1 == p2 and q1 == q2 and s1 == s2, "identical inputs yield identical payloads and scores")
check(deserialize(serialize(deserialize(p1))) == deserialize(p1), "double round trip is stable")

print()
print("== 5. validation paths ==")
for bad, label in [
    ([], "empty samples"),
    ([{"c": 4, "v": 0.5, "y": 0.5}], "class out of range"),
    ([{"c": 0, "v": 1.2, "y": 0.5}], "value out of range"),
]:
    try:
        fit(bad)
        check(False, label + " should raise")
    except ValueError:
        check(True, label + " raises ValueError")
for bad, label in [
    (b"", "empty payload"),
    (b"XXXX" + b"\x00" * 10, "bad magic"),
    (b"S19W" + b"\x00" * 3, "truncated payload"),
]:
    try:
        deserialize(bad)
        check(False, label + " should raise")
    except ValueError:
        check(True, label + " raises ValueError")

print()
if failures:
    print("RESULT: %d FAILURE(S)" % len(failures))
    for f in failures:
        print(" -", f)
    raise SystemExit(1)
print("RESULT: ALL CHECKS PASSED")
