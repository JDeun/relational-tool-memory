"""R5631. Matched fitted controls and expected loss of a single extra check."""

import numpy as np

TRACE_FIELDS = ("gain", "probe", "match", "mismatch")
EXAMPLES = ((0, 4, 3), (4, 0, 3))


def _rates(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (2,) or not ((q > 0) & (q < 1)).all():
        raise ValueError("Expected two interior mismatch probabilities")
    return q


def direct(grid, q):
    """Marginalize six timing/current hypotheses using only the three counts."""
    low, high = _rates(q)
    grid = np.asarray(grid)
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or grid.dtype.kind not in "iu"
        or not ((grid >= 0) & (grid <= 16)).all()
    ):
        raise ValueError("Invalid held counts")
    first, second, last = (
        grid * np.log(high / low) + (16 - grid) * np.log((1 - high) / (1 - low))
    ).T
    # Relative likelihoods against an all-low path. Current high paths
    # are HHH, LHH, LLH. Current low paths are LLL, HLL, HHL.
    low_now = np.stack((np.zeros_like(first), first, first + second), axis=1)
    high_now = np.stack((first + second + last, second + last, last), axis=1)
    z = np.stack((low_now, high_now), axis=-1)
    z[:, 0, :] += np.log(2)
    w = np.exp(z - z.max((1, 2), keepdims=True))
    w /= w.sum((1, 2), keepdims=True)
    return np.column_stack((w[:, :, 1].sum(1), w.sum(2)))


def controls(data, i):
    """Recover each training segment label before pooling at the individual block level."""
    if i not in (0, 1, 2):
        raise ValueError("Invalid training seed")
    m, timing, current, counts = (
        data["train_" + key][i] for key in ("m", "timing", "current", "counts")
    )
    if (
        m.ndim != 2
        or m.shape != timing.shape
        or m.shape != current.shape
        or counts.shape != (*m.shape, 3)
        or any(x.dtype.kind not in "iu" for x in (m, timing, current, counts))
        or not np.isin(m, (8, 12, 24)).all()
        or not np.isin(timing, (0, 1, 2)).all()
        or not np.isin(current, (0, 1)).all()
        or not ((0 <= counts) & (counts <= m[..., None])).all()
    ):
        raise ValueError("Invalid supervised training stream")
    kind = current[..., None] ^ (np.arange(3) < timing[..., None])
    lengths = np.broadcast_to(m[..., None], kind.shape)
    q = np.array(
        [
            (counts[kind == c].sum() + 0.5) / (lengths[kind == c].sum() + 1)
            for c in (0, 1)
        ]
    )
    return q, direct(data["grid"], q)


def _trace(p, q, cost):
    low, high = _rates(q)
    avg = (1 - p) * low + p * high
    gain = (p * (1 - p) * (high - low)) ** 2 / (avg * (1 - avg))
    updated_no = p * (1 - high) / (1 - avg)
    updated_yes = p * high / avg
    return np.column_stack((gain, gain > cost, updated_no, updated_yes))


def score(probs, q, data):
    """Use fitted q for decisions and updates, the true law only for integration."""
    grid = data["grid"]
    joint = np.asarray(data["joint"], float)
    cost = float(data["cost"])
    probs = np.asarray(probs, float)
    if (
        probs.shape != (len(grid), 4)
        or not ((0 <= probs) & (probs <= 1)).all()
        or not np.allclose(probs[:, 1:].sum(1), 1, atol=1e-6, rtol=0)
        or joint.shape != (len(grid), 3, 2)
        or not (joint >= 0).all()
        or not (joint.sum((1, 2)) > 0).all()
        or not (joint.sum((0, 2)) > 0).all()
        or not abs(joint.sum() - 1) < 1e-12
        or not (0 <= cost < 1)
    ):
        raise ValueError("Invalid risk probabilities or evaluation law")
    p, timing = probs[:, 0], probs[:, 1:]
    trace = _trace(p, q, cost)
    probe = trace[:, 1].astype(bool)
    by_time = joint.sum(2)
    by_class = joint.sum(1)
    mass = by_class.sum(1)
    current_loss = (joint * (p[:, None, None] - np.arange(2)) ** 2).sum(2)
    timing_loss = by_time * ((timing[:, None] - np.eye(3)) ** 2).sum(2)
    correct = by_time * (timing.argmax(1)[:, None] == np.arange(3))
    by_timing = []
    for t, prob in enumerate(by_time.sum(0)):
        by_timing.append(
            {
                "current": float(current_loss[:, t].sum() / prob),
                "timing": float(timing_loss[:, t].sum() / prob),
                "modeAccuracy": float(correct[:, t].sum() / prob),
            }
        )

    # Preserve dependence between the new bit and the class being scored.
    # Using an unconditional mean q for both classes would erase the gain.
    actual = _rates(data["q"])
    likelihood = np.stack((1 - actual, actual), axis=1)
    events = by_class[:, :, None] * likelihood
    after = (events * (trace[:, None, 2:] - np.arange(2)[:, None]) ** 2).sum((1, 2))
    before = current_loss.sum(1)
    selected = float(np.where(probe, after, before).sum())
    always = float(after.sum())
    rate = float(mass[probe].sum())
    current = float(before.sum())
    random = rate * always + (1 - rate) * current
    charge = cost * rate

    # Independent Bayes-risk audit under the true joint distribution.
    event_mass = events.sum(1)
    true_updated = events[:, 1] / event_mass
    true_high = by_class[:, 1] / mass
    floor = mass * true_high * (1 - true_high)
    after_floor = (event_mass * true_updated * (1 - true_updated)).sum(1)
    best = np.minimum(floor, after_floor + mass * cost).sum()
    if (
        abs(current - floor.sum() - mass @ (p - true_high) ** 2) > 1e-12
        or abs(
            always
            - after_floor.sum()
            - (event_mass * (trace[:, 2:] - true_updated) ** 2).sum()
        )
        > 1e-12
        or min(current, selected + charge, random + charge, always + cost)
        < best - 1e-12
    ):
        raise ArithmeticError("Inconsistent conditional expected loss")
    examples = {}
    for example in EXAMPLES:
        row = np.flatnonzero((grid == example).all(1))
        if len(row) == 1:
            examples[",".join(map(str, example))] = probs[row[0]].tolist()
    return {
        "current": current,
        "timing": float(timing_loss.sum()),
        "modeAccuracy": float(correct.sum()),
        "byTiming": by_timing,
        "alwaysBrier": always,
        "selectedBrier": selected,
        "randomBrier": random,
        "probeMass": rate,
        "probeCells": int(probe.sum()),
        "probeCost": cost,
        "expectedCost": charge,
        "alwaysWithCost": always + cost,
        "selectedWithCost": selected + charge,
        "randomWithCost": random + charge,
        "gainVsNoProbe": current - selected - charge,
        "gainVsRandom": random - selected,
        "examples": examples,
    }, trace


def oracle(data):
    """Cross-check the probability lower bound independently against R5628."""
    q = data["q"]
    probs = direct(data["grid"], q)
    expected = np.column_stack((data["current"], data["timing"]))
    np.testing.assert_allclose(probs, expected, atol=1e-13, rtol=0)
    summary, trace = score(probs, q, data)
    np.testing.assert_array_equal(trace[:, 1].astype(bool), data["probe"])
    np.testing.assert_allclose(trace[:, 0], data["gain"], atol=1e-14, rtol=0)
    np.testing.assert_allclose(trace[:, 2:], data["updated"], atol=1e-13, rtol=0)
    mass = data["mass"]
    p = data["current"]
    floor = mass @ (p * (1 - p))
    timing_floor = mass @ (1 - (data["timing"] ** 2).sum(1))
    best = floor - mass @ np.maximum(data["gain"] - float(data["cost"]), 0)
    np.testing.assert_allclose(
        [summary["current"], summary["timing"], summary["selectedWithCost"]],
        [floor, timing_floor, best],
        atol=1e-12,
        rtol=0,
    )
    return summary, trace
