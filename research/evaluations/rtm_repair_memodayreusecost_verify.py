"""R8912. Verify prefix cost recovery with paired block multiplicities."""

import numpy as np
import rtm_repair_memodayreusecost_data as data
import rtm_repair_memodayvalve_data as valve
from rtm_repair_memodayonestate_verify import _check
from rtm_repair_memodayserve_verify import _percentile

eq = np.testing.assert_array_equal
PATHS = [0, 2]


def multiplicities():
    """Row zero is the observed panel. Other rows are the paired draws."""
    draws = np.random.default_rng(891101).integers(8, size=(4096, 8))
    frequencies = (draws[:, :, None] == np.arange(8)).sum(1)
    return np.vstack((np.ones(8, dtype=np.int64), frequencies))


def break_even(first, later):
    """Search the integer cumulative curve for its first permanent crossing.

    Inputs are sums of nanosecond differences over 64 and 192 requests.
    Scaling by 192 makes every comparison exact.
    """
    intercept, slope = 3 * int(first), int(later)
    if slope > 0:
        return -1
    if intercept <= 0:
        return 1
    if slope == 0:
        return -1
    low, high = 0, 1
    while intercept + high * slope > 0:
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if intercept + mid * slope > 0:
            low = mid
        else:
            high = mid
    return 1 + high


def _blocks(raw, target):
    _check(target, (64, 4), "target", codes=2)
    _check(raw["timedPred"], (5, 64, 4), "timedPred", codes=2)
    eq(raw["wallMs"].shape, (5, 64, 4))
    wall = raw["wallMs"][PATHS]
    if not np.isfinite(wall).all() or (wall <= 0).any():
        raise ValueError("Expected finite positive elapsed times")
    ns = np.rint(wall.astype(np.float64) * 1_000_000).astype(np.int64)
    if (ns <= 0).any():
        raise ValueError("Elapsed time below one nanosecond")
    first = ns[:, :, 0].reshape(2, 8, 8).sum(2)
    later = ns[:, :, 1:].reshape(2, 8, 24).sum(2)
    hits = (raw["timedPred"][PATHS] == target).reshape(2, 8, 32).sum(2)
    eq(raw["mJ"].shape, (5, 8, 2))
    counters = raw["mJ"][PATHS]
    if counters.dtype.kind not in "iu":
        raise ValueError("Expected integer GPU energy counters")
    start, end = counters[..., 0], counters[..., 1]
    available = bool(((start >= 0) & (end > start)).all())
    energy = (end - start).astype(np.int64) if available else np.zeros_like(hits)
    return np.column_stack((first.T, later.T, hits.T, energy.T)), available


def audit(raw, target, counts):
    """Compute all raw and bootstrap contrasts from eight additive summaries."""
    blocks, available = _blocks(raw, target)
    totals = counts @ blocks
    first, later, hits, mj = np.split(totals, 4, axis=1)
    elapsed = first + later
    first_diff = first[:, 1] - first[:, 0]
    later_diff = later[:, 1] - later[:, 0]
    crossing = break_even(first_diff[0], later_diff[0])
    extra = np.array(
        [
            (elapsed[0, 1] - elapsed[0, 0]) / 1_000_000,
            (mj[0, 1] - mj[0, 0]) / 1000,
        ]
    )
    valid = np.array([True, True, True, available and (hits > 0).all()])
    effects = np.zeros((4, len(counts)))
    effects[0] = first_diff / 64_000_000
    effects[1] = later_diff / 192_000_000
    effects[2] = hits[:, 1] * 1e9 / elapsed[:, 1] - hits[:, 0] * 1e9 / elapsed[:, 0]
    if valid[3]:
        effects[3] = mj[:, 1] / (1000 * hits[:, 1]) - mj[:, 0] / (1000 * hits[:, 0])
    ordered = np.sort(effects[:, 1:], axis=1)
    ci = np.array([[_percentile(row, q) for q in (0.025, 0.975)] for row in ordered])
    return {
        "delta": effects[:, 0],
        "ci": ci,
        "valid": valid,
        "extra": extra,
        "breakEven": crossing,
        "faster": ci[1, 1] < 0 and 1 <= crossing <= 4 and extra[0] < 0,
        "efficient": valid[2:].all() and ci[2, 0] > 0 and ci[3, 1] <= 0,
    }


def report():
    target = valve.read(8899)["target"]
    counts = multiplicities()
    rows = [audit(valve.read(n), target, counts) for n in (8896, 8897)]
    score = data.read(8911)
    verified = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    for key, expected in verified.items():
        eq(score[key].shape, expected.shape, err_msg=key)
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                score[key], expected, atol=1e-12, rtol=1e-12, err_msg=key
            )
        else:
            eq(score[key], expected, strict=True, err_msg=key)
    return {
        "run": 8912,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8896, 8897, 8899, 8911)],
        "layout": "Integer cumulative-time search and paired block multiplicities for filtered internal versus direct requests.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        **{key: verified[key] for key in ("valid", "breakEven", "faster", "efficient")},
    }


if __name__ == "__main__":
    data.io.save(data.file(8912, "verify"), *report())
