"""R9174. Recheck folded binary readers, storage, clocks and paired timings."""

import numpy as np
import rtm_repair_memodayfoldcost_measure as d


def _array(record, key, shape, kinds):
    a = np.asarray(record[key])
    if a.shape != shape or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key} data")
    return a


def _timing(raw):
    cache = _array(raw, "cache", (7,), "iu")
    retained = _array(raw, "retained", (7,), "iu")
    prep = _array(raw, "prep", (7,), "iu")
    state = 256 * 1024 * 4
    head = 2 * (1024 + 1) * 8
    folded = head + 2 * 3584 * 8
    np.testing.assert_array_equal(cache, [2 * state] * 6 + [state])
    np.testing.assert_array_equal(retained, [head, folded] * 3 + [head])
    if np.any(prep <= 0):
        raise ValueError("Expected a positive preparation time for every reader")

    marks = _array(raw, "ticks", (32, 7, 7, 2, 2), "i")
    order = _array(raw, "order", (32,), "iu")
    arms = _array(raw, "arms", (32, 7, 7), "iu")
    if marks.dtype != np.int64 or np.any(marks < 0):
        raise ValueError("Expected nonnegative int64 nanosecond timestamps")
    rng = np.random.default_rng(917201)
    np.testing.assert_array_equal(order, rng.permutation(32))
    position = np.arange(7)
    # Reconstruct the cyclic schedules from their column offsets.
    shifts = (position[None, :] - position[:, None]) % 7
    for i in order:
        np.testing.assert_array_equal(arms[i], rng.permutation(7)[shifts])
    runs = marks[order[:, None, None], arms[order], position[None, :, None]]
    start, stop = runs.reshape(-1, 2, 2).transpose(2, 0, 1)
    if np.any(stop <= start) or np.any(start[1:] < stop[:-1]):
        raise ValueError("Nonpositive or overlapping runs in dispatch order")
    return marks[..., 1] - marks[..., 0]


def _compare(raw, policy):
    # Map each folded reader to the same R9159 arm as its ordinary version.
    original = _array(policy, "scores", (3, 9, 2, 64, 4), "f")
    reference = original[:, [0, 0, 6, 6, 1, 1, 4]].astype(float)
    scores = _array(raw, "scores", reference.shape, "f")
    measured = _array(raw, "measured", (32, 7, 7, 8), "f")
    restored = np.all(scores[0] == scores[2], axis=(1, 2, 3))
    # Each timed run covers both languages for the first, clean tenant.
    timed = measured.transpose(1, 2, 0, 3).reshape(7, 7, 64, 4)
    clean = reference[0, :, 0][:, None]
    maximum = np.maximum(
        np.abs(scores - reference).max(axis=(0, 2, 3, 4)),
        np.abs(timed - clean).max(axis=(1, 2, 3)),
    )
    mismatch = np.count_nonzero((scores > 0) != (reference > 0), axis=(0, 2, 3, 4))
    mismatch += np.count_nonzero((timed > 0) != (clean > 0), axis=(1, 2, 3))
    return maximum, mismatch, restored


def _percentile(samples, numerator, denominator):
    ordered = np.sort(samples, axis=0)
    i, r = divmod((len(samples) - 1) * numerator, denominator)
    return ordered[i] + (ordered[i + 1] - ordered[i]) * (r / denominator)


def _ratio(total):
    return total[..., :6:2, :] / total[..., 1:6:2, :]


def check(raw, policy, expected):
    ns = _timing(raw)
    maximum, mismatch, restored = _compare(raw, policy)
    by_policy = ns.sum(axis=2)
    elapsed = by_policy.sum(axis=0)
    samples = ns.transpose(0, 2, 1, 3).reshape(-1, 7, 2)
    p50 = _percentile(samples, 1, 2) / 1e6
    p95 = _percentile(samples, 19, 20) / 1e6
    ratio = _ratio(elapsed)

    # Resample policies, keeping all seven repeats and both clocks together.
    rows = np.random.default_rng(917305).integers(32, size=(4096, 32))
    weights = np.stack([np.bincount(row, minlength=32) for row in rows])
    draws = (weights @ by_policy.reshape(32, 14)).reshape(4096, 7, 2)
    sampled = _ratio(draws)
    ci = np.stack([_percentile(sampled, q, 40) for q in (1, 39)], axis=-1)
    faithful = restored & (maximum <= 1e-4) & (mismatch == 0)
    passed = (
        faithful[:6].reshape(3, 2).all(axis=1)
        & (ratio >= 1.05).all(axis=1)
        & (ci[..., 0] > 1).all(axis=1)
        & (p95[1:6:2, 0] <= 1.05 * p95[:6:2, 0])
    )
    for key, a in (("mismatch", mismatch), ("restored", restored), ("passed", passed)):
        kinds = "b" if a.dtype.kind == "b" else "iu"
        np.testing.assert_array_equal(
            _array(expected, key, a.shape, kinds), a, err_msg=key
        )
    for key, a in (
        ("seconds", elapsed / 1e9),
        ("p50", p50),
        ("p95", p95),
        ("ratio", ratio),
        ("ci", ci),
        ("maxError", maximum),
    ):
        np.testing.assert_allclose(
            _array(expected, key, a.shape, "f"), a, rtol=1e-10, atol=1e-10, err_msg=key
        )
    return {
        "reproduced": np.array(True),
        "maxError": maximum,
        "mismatch": mismatch,
        "restored": restored,
        "ratio": ratio,
        "ci": ci,
        "passed": passed,
    }


def report():
    checked = check(d.read(9172), d.source.read(9159), d.read(9173))
    return {
        "run": 9174,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9159, 9172, 9173)],
        "layout": "Reconstruction of cached-input and reader bytes, seeded rotations, "
        "clocks, R9159 actions across revisions and timed repeats, exact restoration "
        "and paired policy intervals. Ratios compare ordinary to folded readers "
        "for signed query, direct 17 and erased, with wall time then CPU time.",
    }, checked


if __name__ == "__main__":
    d.io.save(d.file(9174, "verify"), *report())
