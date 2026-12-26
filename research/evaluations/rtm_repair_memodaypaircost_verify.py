"""R9151. Audit joint-tenant timing, storage and completed correct actions."""

import numpy as np
import rtm_repair_memodaypaircost_measure as data


def _timing(raw):
    for key, shape in (
        ("ticks", (32, 4, 2, 2)),
        ("order", (32, 5)),
        ("tokens", (32, 4)),
        ("blocks", (32, 4)),
        ("clone", (32, 4)),
        ("bytes", (4,)),
        ("peak", ()),
        ("load", ()),
    ):
        a = np.asarray(raw[key])
        if a.shape != shape or a.dtype.kind not in "iu":
            raise ValueError(f"Invalid {key} measurements")
    marks = np.asarray(raw["start"])
    if (
        raw["peak"] <= 0
        or raw["load"] <= 0
        or marks.ndim != 1
        or marks.size < 2
        or marks.dtype.kind not in "iu"
        or marks[0] < 0
        or np.any(marks[1:] <= marks[:-1])
    ):
        raise ValueError("Invalid process memory, checkpoint or setup times")

    # Each bilingual readout stores three double vectors and a scalar per
    # language. Each relation slot holds six int64 entries and one float32.
    head = 2 * (3 * 1024 + 1) * 8
    slots = 2 * 64 * (6 * 8 + 4)
    storage = [2 * head + slots, head + slots, head, head + slots]
    tokens = raw["tokens"]
    if (
        np.any(tokens <= 0)
        or np.any(tokens != tokens[:, :1])
        or np.any(raw["blocks"] != [18, 16, 17, 17])
        or not np.array_equal(raw["bytes"], storage)
        or np.any(raw["clone"][:, 1:] != 0)
        or np.any(raw["clone"][:, 0] != tokens[:, 0].astype(np.int64) * 4096)
    ):
        raise ValueError("Inconsistent token counts, block executions or tensor bytes")

    policy, arms = raw["order"][:, :1], raw["order"][:, 1:]
    if not np.array_equal(np.sort(policy.ravel()), np.arange(32)) or np.any(
        np.sort(arms, axis=1) != np.arange(4)
    ):
        raise ValueError("Expected each policy and every path exactly once")
    _, frequency = np.unique(arms, axis=0, return_counts=True)
    if (
        len(frequency) != 24
        or np.any(frequency > 2)
        or any(np.any((arms == j).sum(axis=0) != 8) for j in range(4))
    ):
        raise ValueError("Unbalanced execution order")
    ticks = raw["ticks"]
    if ticks.dtype != np.int64:
        raise ValueError("Expected int64 nanosecond counters")
    ordered = ticks[policy, arms].reshape(128, 2, 2)
    starts, ends = ordered[..., 0], ordered[..., 1]
    if np.any(starts <= 0) or np.any(starts >= ends) or np.any(starts[1:] < ends[:-1]):
        raise ValueError("Nonpositive or overlapping measurement intervals")
    return ticks[..., 1] - ticks[..., 0]


def _actions(raw, policy, labels):
    measured = raw["scores"]
    signs = policy["direction"][0]
    if (
        measured.shape != (32, 4, 2, 2, 4)
        or measured.dtype.kind != "f"
        or not np.isfinite(measured).all()
        or labels.shape != (64, 4)
        or not np.isin(labels, (0, 1)).all()
        or signs.shape != (2, 64)
        or not np.isin(signs, (-1, 1)).all()
        or not np.array_equal(signs[0], -signs[1])
    ):
        raise ValueError("Invalid scores, labels or tenant directions")
    # Undo batching. Each action pair belongs to a single bilingual policy.
    scores = measured.transpose(1, 2, 0, 3, 4).reshape(4, 2, 64, 4).astype(float)
    reference = policy["scores"][0, [0, 6, 1, 7]].astype(float)
    actions = scores > 0
    if not np.isfinite(reference).all() or not np.array_equal(actions, reference > 0):
        raise ValueError("Timed decisions disagree with R9146")
    if not np.array_equal(actions[2, 0], actions[2, 1]):
        raise ValueError("Erased actions depend on tenant identity")
    maximum = np.abs(scores - reference).max(axis=(1, 2, 3))
    target = (signs[..., None] > 0) == labels
    pair = (actions == target).sum(axis=1)
    both = (pair == 2).sum(axis=(1, 2))
    counts = pair.reshape(4, 32, 8).sum(axis=2).T
    return counts, both, maximum


def _percentile(values, numerator, denominator):
    ordered = np.sort(values, axis=0)
    i, r = divmod((len(values) - 1) * numerator, denominator)
    return ((denominator - r) * ordered[i] + r * ordered[i + 1]) / denominator


def _ratios(hits, ns):
    if np.any(hits[..., 1:] <= 0) or np.any(ns <= 0):
        raise ValueError("Undefined correct-action throughput ratio")
    speed = hits[..., None] / (ns / 1e9)
    return speed[..., :1, :] / speed[..., 1:, :]


def check(raw, policy, labels, expected):
    ns = _timing(raw)
    counts, both, maximum = _actions(raw, policy, labels)
    hits = counts.sum(axis=0)
    if hits[0] <= 0:
        raise ValueError("No correct internal actions")
    elapsed = ns.sum(axis=0)
    seconds = elapsed / 1e9
    ratio = _ratios(hits, elapsed)
    p50 = _percentile(ns, 1, 2) / 1e6
    p95 = _percentile(ns, 19, 20) / 1e6

    # Use the same policy multiplicities for both tenants, clocks and all arms.
    rows = np.random.default_rng(915005).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in rows])
    sampled = (weights @ ns.reshape(32, 8)).reshape(4096, 4, 2)
    ratios = _ratios(weights @ counts, sampled)
    ci = np.stack([_percentile(ratios, q, 40) for q in (1, 39)], axis=-1)
    passed = np.array(
        [
            hits[0] + 4 >= hits[j]
            and np.min(ratio[j - 1]) >= 1.05
            and np.min(ci[j - 1, :, 0]) > 1
            and p95[0, 0] <= 1.05 * p95[j, 0]
            for j in (1, 2, 3)
        ]
    )
    for key, value in (("hits", hits), ("both", both), ("passed", passed)):
        if expected[key].shape != value.shape:
            raise ValueError(f"Incorrect {key} shape")
        np.testing.assert_array_equal(expected[key], value, err_msg=key)
    for key, value in (
        ("maxError", maximum),
        ("seconds", seconds),
        ("p50", p50),
        ("p95", p95),
        ("correctPerSecond", hits[:, None] / seconds),
        ("msPerCorrect", 1000 * seconds / hits[:, None]),
        ("ratio", ratio),
        ("ci", ci),
    ):
        if expected[key].shape != value.shape:
            raise ValueError(f"Incorrect {key} shape")
        np.testing.assert_allclose(
            expected[key], value, rtol=1e-10, atol=1e-10, equal_nan=False, err_msg=key
        )
    return {
        "reproduced": np.array(True),
        "passed": passed,
        "maxError": maximum,
        "ratio": ratio,
        "ci": ci,
    }


def report():
    rng = np.random.default_rng(914401)
    labels = np.stack([rng.permutation(4) % 2 == 0 for _ in range(64)])
    result = check(data.read(9149), data.source.read(9146), labels, data.read(9150))
    return {
        "run": 9151,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9144, 9146, 9149, 9150)],
        "layout": "Balanced order and clocks, per-path storage and copies, frozen "
        "tenant decisions, paired policy goodput intervals and adoption criteria.",
    }, result


if __name__ == "__main__":
    data.io.save(data.file(9151, "verify"), *report())
