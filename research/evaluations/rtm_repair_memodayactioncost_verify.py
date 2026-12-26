"""R9108. Independent clock, action, matched-tenant and goodput audit."""

from collections import Counter
from itertools import permutations

import numpy as np


def _measurements(raw):
    for field, shape in (
        ("ticks", (32, 2, 3, 2, 2)),
        ("order", (64, 5)),
        ("depth", (32, 2, 3)),
        ("bytes", (3,)),
    ):
        x = raw[field]
        if x.shape != shape or x.dtype.kind not in "iu":
            raise ValueError(f"Expected an integer {field} table with shape {shape}")
    if np.any(raw["bytes"] <= 0) or np.any(raw["depth"] != [18, 17, 18]):
        raise ValueError("Invalid retained tensor size or block depth")
    end = np.zeros(2, dtype=np.int64)
    orders = Counter()
    seen = set()
    durations = np.empty((32, 2, 3, 2), dtype=float)
    for row in raw["order"].tolist():
        i, t, *arms = row
        if (i, t) in seen or i not in range(32) or t not in (0, 1):
            raise ValueError("Duplicate or invalid policy and tenant")
        seen.add((i, t))
        if sorted(arms) != [0, 1, 2]:
            raise ValueError("Not a three-path permutation")
        orders[tuple(arms)] += 1
        for arm in arms:
            start, stop = raw["ticks"][i, t, arm].T
            if np.any(start < end) or np.any(start >= stop):
                raise ValueError("Overlapping or nonpositive timer window")
            durations[i, t, arm] = stop - start
            end = stop
    if any(orders[p] not in (10, 11) for p in permutations(range(3))):
        raise ValueError("Unbalanced execution orders")
    return durations


def _responses(raw, policy, labels):
    scores = raw["scores"].astype(float)
    if scores.shape != (32, 2, 3, 2, 4) or not np.isfinite(scores).all():
        raise ValueError("Missing score or invalid batch shape")
    direction = policy["direction"][0]
    if (
        labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or direction.shape != (2, 64)
        or not np.isin(direction, (-1, 1)).all()
        or not np.array_equal(direction[0], -direction[1])
    ):
        raise ValueError("Expected binary labels and opposite tenant actions")
    reference = policy["scores"][0]
    # Reverse the acquisition grouping. Keep both translations side by side.
    full = scores.transpose(2, 1, 0, 3, 4).reshape(3, 2, 64, 4)
    maximum = []
    for measured, stored in enumerate((1, 5, 0)):
        v = reference[stored].astype(float)
        if not np.isfinite(v).all() or not np.array_equal(full[measured] > 0, v > 0):
            raise ValueError("Measured action differs from its frozen branch")
        maximum.append(np.abs(v - full[measured]).max())
    target = np.where(direction[..., None] > 0, labels, 1 - labels)
    decisions = full > 0
    if not np.array_equal(decisions[2, 0], decisions[2, 1]):
        raise ValueError("Erased decisions depend on the tenant")
    correct = decisions == target
    both = (correct[:, 0] & correct[:, 1]).sum((1, 2))
    counts = np.stack(
        [correct[:, :, i : i + 2, :].sum((1, 2, 3)) for i in range(0, 64, 2)]
    )
    return counts, both, np.asarray(maximum)


def _percentile(values, numerator, denominator):
    ordered = np.sort(values, axis=0)
    i, r = divmod((len(values) - 1) * numerator, denominator)
    return ((denominator - r) * ordered[i] + r * ordered[i + 1]) / denominator


def _ratios(hits, elapsed):
    if (hits[..., 1:] <= 0).any() or (elapsed <= 0).any():
        raise ValueError("Undefined time per correct response")
    speed = hits[..., None] / elapsed
    return speed[..., :1, :] / speed[..., 1:, :]


def _intervals(counts, elapsed):
    # Compare pooled successes per time. Each draw gives a whole policy's
    # two tenants and translations the same multiplicity in all three arms.
    rng = np.random.default_rng(910705)
    weights = np.stack(
        [np.bincount(rng.choice(32, 32), minlength=32) for _ in range(4096)]
    )
    totals = weights @ counts
    times = (weights @ elapsed.reshape(32, 6)).reshape(4096, 3, 2)
    samples = _ratios(totals, times / 1e9)
    return np.stack([_percentile(samples, q, 40) for q in (1, 39)], axis=-1)


def check(raw, policy, labels, expected):
    batches = _measurements(raw)
    counts, both, maximum = _responses(raw, policy, labels)
    hits = counts.sum(0)
    if hits[0] <= 0:
        raise ValueError("Time per correct amplified response is undefined")
    elapsed = batches.sum(1)
    seconds = elapsed.sum(0) / 1e9
    arms = batches.reshape(64, 3, 2)
    p50 = _percentile(arms, 1, 2) / 1e6
    p95 = _percentile(arms, 19, 20) / 1e6
    ratio = _ratios(hits, seconds)
    ci = _intervals(counts, elapsed)
    passed = np.asarray(
        [
            hits[0] + 4 >= hits[j]
            and np.min(ratio[j - 1]) >= 1.05
            and np.min(ci[j - 1, :, 0]) > 1
            and p95[0, 0] <= 1.05 * p95[j, 0]
            for j in (1, 2)
        ]
    )
    for key, x in (("hits", hits), ("both", both), ("passed", passed)):
        np.testing.assert_array_equal(expected[key], x)
    for key, x in (
        ("maxError", maximum),
        ("p50", p50),
        ("p95", p95),
        ("seconds", seconds),
        ("correctPerSecond", hits[:, None] / seconds),
        ("msPerCorrect", seconds * 1000 / hits[:, None]),
        ("ratio", ratio),
        ("ci", ci),
    ):
        np.testing.assert_allclose(
            expected[key], x, atol=1e-10, rtol=1e-10, equal_nan=False, err_msg=key
        )
    return {
        "passed": passed,
        "maxError": maximum,
        "ratio": ratio,
        "ci": ci,
        "reproduced": np.asarray(True),
    }


def report():
    import rtm_repair_memodayactioncost_measure as data

    checked = check(
        data.read(9106), data.source.read(9100), data.source.labels(), data.read(9107)
    )
    return {
        "run": 9108,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9097, 9100, 9106, 9107)],
        "layout": "Clock windows and frozen actions verified. Goodput ratios and paired intervals compare amplified with signed f and erased paths, by wall and process CPU clocks.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodayactioncost_measure as data

    data.io.save(data.file(9108, "verify"), *report())
