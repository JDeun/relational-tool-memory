"""R8517. Independent paired replay of route and readout effects."""

import numpy as np


def _gaps(group_hits):
    """One model at a time. Input is draw by route by reader."""
    deltas = []
    for column in (0, 5, 6, 27, 8, 16):
        trials = group_hits[:, :, column]
        deltas.extend((trials[:, 0] - trials[:, 1], trials[:, 0] - trials[:, 2]))
    a = group_hits[:, 0]
    margins = a[:, :1] - a
    deltas.extend(margins[:, j] for j in (3, 2, 6, 5))
    deltas.append(margins[:, 8:24].min(axis=1))
    deltas.append(margins[:, 24])
    deltas.append(margins[:, [*range(8, 24), *range(25, 33)]].min(axis=1))
    return np.column_stack(deltas) / 24576


def _sum_draws(groups, draws):
    """Index with replacement directly, without building multiplicity weights."""
    total = np.empty((4097, *groups.shape[1:]), dtype=np.int64)
    total[0] = groups.sum(axis=0)
    for start in range(0, 4096, 64):
        block = draws[start : start + 64]
        total[start + 1 : start + 65] = groups[block].sum(axis=1)
    return total


def recount(choice, target, selected, stale, changed, score):
    choice, target, selected, stale, changed = map(
        np.asarray, (choice, target, selected, stale, changed)
    )
    if choice.shape != (3, 2, 3, 8192, 36) or target.shape != (8192,):
        raise ValueError("Invalid prediction or target dimensions")
    for x in (choice, target):
        if x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 3:
            raise ValueError("Invalid day")
    if (
        selected.shape != (8192,)
        or stale.shape != (3, 8192)
        or changed.shape != stale.shape
        or any(x.dtype != np.bool_ for x in (selected, stale, changed))
    ):
        raise ValueError("Invalid selection or source flags")
    queried = np.flatnonzero(selected)
    cells = (queried // 256) * 64 + queried % 64
    if not np.array_equal(np.sort(cells), np.arange(2048)):
        raise ValueError("Each quartet must query one stream at each step")
    if stale[:, ~selected].any() or changed[~stale].any():
        raise ValueError("Inconsistent selection or source indicators")

    draws = np.random.default_rng(851604).integers(32, size=(4096, 32))
    count = np.empty((3, 2, 3, 36), dtype=np.int64)
    samples = []
    for model in range(2):
        hits = choice[:, model] == target[:, None]
        count[:, model] = hits.sum(axis=2)
        per_order = hits.sum(axis=1).transpose(1, 0, 2)
        groups = per_order.reshape(32, 256, 3, 36).sum(axis=1)
        samples.append(_gaps(_sum_draws(groups, draws)))
    gaps = np.stack(samples, axis=1)
    delta = gaps[0]
    bounds = np.percentile(gaps[1:], (2.5, 97.5), axis=0).transpose(1, 2, 0)

    # Count stale responses instead of matches with archive values. Fresh
    # improvement equals the baseline's stale count minus the adaptive count.
    flags = np.stack((stale[:, queried], changed[:, queried]), axis=0)
    events = flags.reshape(2, 3, 32, 64).sum(axis=3).transpose(2, 0, 1)
    tally = _sum_draws(events, draws)
    source = (tally[:, :, 1:] - tally[:, :, :1]).reshape(4097, 4) / len(queried)
    limits = np.percentile(source[1:], (2.5, 97.5), axis=0).T
    result = {
        "counts": count,
        "accuracy": count.mean(axis=2) / 8192,
        "delta": delta,
        "interval": bounds,
        "freshCounts": len(queried) - tally[0, 0],
        "changedCounts": tally[0, 1],
        "sourceDelta": source[0],
        "sourceInterval": limits,
        "routing": np.asarray(source[0, :2].min() >= 0.05 and limits[:2, 0].min() > 0),
    }
    for name, cols, minimum in (
        ("useful", (0, 1), 0.001),
        ("location", (15, 16), 0.002),
        ("intrinsic", (17, 18), 0.02),
    ):
        result[name] = (delta[:, cols].min(axis=1) >= minimum) & (
            bounds[:, cols, 0].min(axis=1) > 0
        )
    for key, expected in result.items():
        actual = np.asarray(score[key])
        if actual.shape != expected.shape or actual.dtype.kind != expected.dtype.kind:
            raise AssertionError(f"Wrong shape or type for {key}")
        if expected.dtype.kind == "f":
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, expected, err_msg=key)
    return result
