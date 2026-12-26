"""R8253. Reconstruct paired performance by marginalizing every report event."""

import numpy as np


def _validate(h, table, reply, target, keep, group, ref):
    for x, shape in (
        (table, (2, 128, 3, 8, 26)),
        (keep, (2, 128, 8)),
        (h["outcome"], (2, 128, 8, 8)),
    ):
        if x.shape != shape or x.dtype.kind != "b":
            raise ValueError(f"Expected Boolean observations of shape {shape}")
    if not (keep.sum(axis=-1) == 7).all():
        raise ValueError("Retain seven states per wording")
    for x, shape, n in (
        (reply, (2, 128), 2),
        (target, (128, 8), 2),
        (h["route"], (2, 2, 128, 4, 2, 2, 26), 3),
        (h["mapRule"], (2, 2, 128, 4, 2, 2), 8),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < 0).any()
            or (x >= n).any()
        ):
            raise ValueError("Invalid branch, rule or binary response")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected eight wordings per family")
    for x, shape, axes in (
        (h["mass"], (2, 4, 2, 2), (1, 2, 3)),
        (ref, (2, 2, 128, 6, 3), -1),
    ):
        if (
            x.shape != shape
            or x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or (x < 0).any()
            or not np.allclose(x.sum(axis=axes), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Expected normalized branch probabilities")


def _expected(h, env, model, answer, branches, rules, ref):
    """Accumulate probabilities only after checking each complete decision set."""
    row = np.arange(128)
    readers = np.arange(26)
    result = np.zeros((128, 177), np.float64)
    for old, fresh, correct in np.ndindex(4, 2, 2):
        probability = h["mass"][env, old, fresh, correct]
        reported = answer if correct else 1 - answer
        key = (env, model, row, old, fresh, reported)
        branch = h["route"][key]
        rule = h["mapRule"][key]
        result[:, :26] += probability * branches[row[:, None], branch, readers]
        result[:, 26] += probability * rules[row, rule]

    # Reference probabilities are over skip, correct and inverted. The frozen
    # action table instead records skip, bit 0 and bit 1 in that order.
    reference = ref[env, model]
    by_policy = (
        reference[..., 0, None] * branches[:, None, 0]
        + reference[..., 1, None] * branches[row, 1 + answer][:, None]
        + reference[..., 2, None] * branches[row, 2 - answer][:, None]
    )
    result[:, 27:33] = by_policy[:, :, 0]
    result[:, 33:] = by_policy[:, :, 2:].reshape(128, 144)
    return result


def _lead(pooled):
    best = np.column_stack(
        (
            pooled[:, 27:33].max(axis=1),
            pooled[:, 2:26].max(axis=1),
            pooled[:, 26],
            pooled[:, 33:].max(axis=1),
        )
    )
    return pooled[:, :1] - best


def check(h, table, reply, target, keep, group, ref, z):
    """Check the score archive without using the primary scorer or its policies."""
    _validate(h, table, reply, target, keep, group, ref)
    truth = target[None, :, :, None]
    branches = ((table == truth[:, :, None]) | ~keep[:, :, None, :, None]).all(axis=3)
    rules = ((h["outcome"] == truth) | ~keep[..., None]).all(axis=2)
    draw = np.random.default_rng(825104).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    copies = np.ones((4097, 16), np.float64)
    copies[1:] = 0
    np.add.at(copies[1:], (np.arange(4096)[:, None], draw.reshape(4096, 16)), 1)
    rate = np.empty((2, 2, 177))
    delta = np.empty((2, 2, 4))
    interval = np.empty((2, 2, 4, 2))
    for env, m in np.ndindex(2, 2):
        word = _expected(
            h, env, m, reply[m].astype(np.int64), branches[m], rules[m], ref
        )
        family = np.zeros((16, 177), np.float64)
        np.add.at(family, group, word)
        rates = (copies @ family) / 128
        gaps = _lead(rates)
        rate[env, m] = rates[0]
        delta[env, m] = gaps[0]
        interval[env, m] = np.percentile(gaps[1:], [2.5, 97.5], axis=0).T
    passed = (delta >= (0.005, 0.02, 0.02, 0.02)) & (interval[..., 0] > 0)
    result = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "useful": passed[..., 0],
        "internal": passed.all(axis=-1),
    }
    for name, value in result.items():
        actual = np.asarray(z[name])
        if actual.shape != value.shape or actual.dtype.kind != value.dtype.kind:
            raise AssertionError(f"Invalid type or shape for {name}")
        np.testing.assert_allclose(actual, value, atol=1e-12, rtol=0, err_msg=name)
    return result
