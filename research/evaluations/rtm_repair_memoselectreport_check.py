"""R8250. Reconstruct report choices with sentence-specific branch probabilities."""

import numpy as np


def _validate(weights, table, reply, target, keep, group):
    if (
        weights.shape != (2, 2, 128, 6, 3)
        or weights.dtype != np.float64
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.allclose(weights.sum(axis=-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected three branch probabilities per policy and sentence")
    if table.shape != (2, 128, 3, 8, 26) or table.dtype.kind != "b":
        raise ValueError("Expected Boolean actions from 26 readers")
    for x, shape in ((reply, (2, 128)), (target, (128, 8))):
        if x.shape != shape or x.dtype.kind not in "iu" or not np.isin(x, (0, 1)).all():
            raise ValueError("Expected binary integer replies and targets")
    if (
        keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(axis=2) == 7).all()
    ):
        raise ValueError("Retain seven decisions per model and sentence")
    if (
        group.shape != (128,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Expected 16 families of eight sentences each")


def _gaps(rates):
    # The disabled reader is diagnostic only. Select a single direct reader
    # and policy for the whole paired resample, never separately by family.
    direct = rates[:, :, 2:].max(axis=(1, 2))
    return rates[:, 0, 0, None] - np.column_stack((rates[:, 1:, 0], direct))


def check(weights, table, reply, target, keep, group, score):
    """Check the five registered fields independently of the primary scorer."""
    _validate(weights, table, reply, target, keep, group)
    draws = np.random.default_rng(824804).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    freq = np.ones((4097, 16), np.float64)
    freq[1:] = 0
    np.add.at(freq[1:], (np.arange(4096)[:, None], draws.reshape(4096, 16)), 1)
    rate = np.empty((2, 2, 6, 26))
    delta = np.empty((2, 2, 6))
    interval = np.empty((2, 2, 6, 2))
    for model in range(2):
        errors = (table[model] != target[:, None, :, None]) & keep[
            model, :, None, :, None
        ]
        wins = ~errors.any(axis=2)
        label = reply[model].astype(np.int64)
        branch = np.column_stack((np.zeros(128, np.int64), 1 + label, 2 - label))
        outcomes = wins[np.arange(128)[:, None], branch]
        for env in range(2):
            # Mix only after grading all seven decisions together, and before
            # pooling sentences with different chances of seeing each reply.
            expected = weights[env, model] @ outcomes
            family = np.zeros((16, 6, 26), np.float64)
            np.add.at(family, group, expected)
            pooled = (freq @ family.reshape(16, 156)).reshape(-1, 6, 26) / 128
            gaps = _gaps(pooled)
            rate[env, model] = pooled[0]
            delta[env, model] = gaps[0]
            interval[env, model] = np.quantile(gaps[1:], (0.025, 0.975), axis=0).T

    positive = interval[..., 0] > 0
    selective = ((delta[..., 1:5] >= 0.005) & positive[..., 1:5]).all(axis=-1)
    result = {
        "rate": rate,
        "delta": delta,
        "interval": interval,
        "selective": selective,
        "internal": selective & (delta[..., 5] >= 0.02) & positive[..., 5],
    }
    for key, expected in result.items():
        actual = np.asarray(score[key])
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError(f"Invalid shape or dtype for {key}")
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=key)
    return result
