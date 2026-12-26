"""Audit sealed CPU prefix-sharing counters from token IDs without labels or model code."""

from statistics import median

import numpy as np


def _integers(data, key, shape, minimum=0, *, exact=True):
    x = np.asarray(data[key])
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (exact and x.dtype != np.int64)
        or x.min() < minimum
    ):
        raise ValueError(f"Invalid compact capture: {key}")
    return x


def _positions(raw, original):
    order = _integers(raw, "order", (8, 8), exact=False)
    rng = np.random.default_rng(976201)
    for row in order:
        np.testing.assert_array_equal(row, rng.permutation(8))
    width = int(_integers(raw, "width", (), 1, exact=False).item())
    lengths = _integers(raw, "lengths", (8, 8), 1)
    np.testing.assert_array_equal(lengths, _integers(original, "lengths", (8, 8), 1))
    if lengths.max() > width:
        raise ValueError("Valid token count exceeds original width")
    shared = _integers(raw, "shared", (8, 4))
    tokens = _integers(raw, "ids", (8, 8, width))
    positions = np.arange(width)
    if (tokens[positions >= lengths[..., None]] != 0).any():
        raise ValueError("Expected zero right padding")
    bad = tokens[:, ::2] != tokens[:, 1::2]
    ends = np.minimum(lengths[:, ::2], lengths[:, 1::2]) - 1
    first = np.argmax(bad | (positions >= ends[..., None]), axis=-1)
    np.testing.assert_array_equal(shared, first)
    counters = _integers(raw, "counts", (2, 4, 8, 4), 1)
    valid = common = trimmed = 0
    full = width * 8
    for b, row in enumerate(lengths):
        for pair, prefix in enumerate(shared[b]):
            if prefix >= min(row[2 * pair : 2 * pair + 2]):
                raise ValueError("Prefix overlaps a final token")
        size = sum(map(int, row))
        saved = sum(map(int, shared[b]))
        local = 8 * int(max(row))
        for arm in range(4):
            np.testing.assert_array_equal(counters[0, arm, b], [full, full, size, full])
            np.testing.assert_array_equal(
                counters[1, arm, b], [full, local, size, size - saved]
            )
        valid += size
        common += saved
        trimmed += local
    # Each total refers to one path over all batches.
    return {
        "full": full * 8,
        "trimmed": trimmed,
        "valid": valid,
        "shared": common,
        "unique": valid - common,
    }


def _equivalence(raw, original):
    prior, scores = original["scores"], raw["scores"]
    for array, shape in ((prior, (7, 8, 4, 2)), (scores, (2, 4, 8, 4, 2))):
        if (
            array.shape != shape
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError("Invalid FP32 score capture")
    error = np.empty((2, 4))
    flips = np.empty((2, 4), np.int64)
    for mode, reference in enumerate((prior[:4], scores[0])):
        for arm in range(4):
            pairs = [
                (float(x), float(y))
                for x, y in zip(
                    reference[arm].flat, scores[mode, arm].flat, strict=True
                )
            ]
            error[mode, arm] = max(abs(x - y) for x, y in pairs)
            flips[mode, arm] = sum((x > 0) != (y > 0) for x, y in pairs)
    return {
        "maxError": error,
        "flips": flips,
        "same": (error.max(0) <= 0.002) & (flips.sum(0) == 0),
    }


def _resources(raw, same):
    ns, peak, start = [
        _integers(raw, k, (2, 4, 8), 1) for k in ("ns", "peak", "baseline")
    ]
    if (peak < start).any():
        raise ValueError("Peak RSS below starting RSS")
    added = peak - start
    stats = {
        name: np.empty((2, 4)) for name in ("seconds", "medianMs", "minMs", "maxMs")
    }
    totals = [[], []]
    for mode, arm in np.ndindex(2, 4):
        row = list(map(int, ns[mode, arm]))
        total = sum(row)
        totals[mode].append(total)
        stats["seconds"][mode, arm] = total / 1e9
        stats["medianMs"][mode, arm] = median(row) / 1e6
        stats["minMs"][mode, arm] = min(row) / 1e6
        stats["maxMs"][mode, arm] = max(row) / 1e6
    high = peak.max(-1).tolist()
    extra = added.max(-1).tolist()
    if min(extra[0]) <= 0:
        raise ValueError("Standard peak increase must be positive")
    stats["peakMiB"] = np.asarray(high) / 2**20
    stats["extraMiB"] = np.asarray(extra) / 2**20
    for key, values in (("timeSavedPct", totals), ("extraSavedPct", extra)):
        stats[key] = np.asarray(
            [(a - b) * 100 / a for a, b in zip(*values, strict=True)]
        )
    stats["kept"] = np.array(
        [
            bool(same[j])
            and 10 * totals[1][j] <= 9 * totals[0][j]
            and 10 * extra[1][j] <= 9 * extra[0][j]
            and high[1][j] <= high[0][j]
            for j in range(4)
        ]
    )
    details = {
        "wallNs": totals,
        "peakBytes": high,
        "extraBytes": extra,
        "timeWins": (ns[1] < ns[0]).sum(-1).tolist(),
        "extraWins": (added[1] < added[0]).sum(-1).tolist(),
        "peakWins": (peak[1] < peak[0]).sum(-1).tolist(),
        "batchMs": (ns / 1e6).tolist(),
        "pairedTimeSavedMs": ((ns[0] - ns[1]) / 1e6).tolist(),
    }
    return stats, details


def check(raw, original, summary):
    """Reconstruct both comparisons and all four adoption decisions."""
    positions = _positions(raw, original)
    expected = _equivalence(raw, original)
    resources, details = _resources(raw, expected["same"])
    expected.update(resources)
    for key, reference in expected.items():
        if key not in summary:
            raise ValueError(f"Missing summary field: {key}")
        value = np.asarray(summary[key])
        if value.shape != reference.shape:
            raise ValueError(f"Wrong summary shape: {key}")
        if reference.dtype.kind == "f":
            if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(f"Invalid summary value: {key}")
            np.testing.assert_allclose(
                value, reference, atol=1e-12, rtol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            if value.dtype.kind != reference.dtype.kind:
                raise ValueError(f"Invalid summary type: {key}")
            np.testing.assert_array_equal(value, reference, err_msg=key)
    return {
        "reproduced": True,
        "positionsPerArm": positions,
        **details,
        **{key: value.tolist() for key, value in expected.items()},
    }
