"""R8141 paired decisions after transfer of estimated service changes."""

import numpy as np


def _by_pair(truth, target, states, amount):
    # Index each reporter by provider, policy, true state and estimated state.
    # Each policy supplies 256 reporters to each provider's 4 x 4 table.
    pair = np.arange(1024)[:, None, None] // 32
    code = (pair * 25 + np.arange(25)) * 16 + 4 * truth[..., None] + states
    hist = np.bincount(code.ravel(), minlength=32 * 25 * 16).reshape(32, 25, 16)

    # A display earns one point only when both requests are correct. Keep the
    # true-state axis separate from the one indexing the frozen predictions.
    correct = amount[:, :, :, None] == target[None, None, :, :, None, None, :, None]
    points = correct.all(axis=6).sum(axis=5, dtype=np.int64)
    return hist @ points.reshape(2, 2, 32, 16, 22)


def _comparisons(by_pair, n):
    hard = by_pair[:, 1]
    reviewed = hard[:, :, 18]
    # Keep every direct competitor available until after provider aggregation.
    columns = np.concatenate(
        (
            reviewed[..., :1],
            hard[:, :, 12, :1],
            hard[:, :, 6, :1],
            reviewed[..., 1:4],
            reviewed[..., 8:],
        ),
        axis=-1,
    )

    def lead(total):
        direct = total[..., 6:].max(axis=-1, keepdims=True)
        rivals = np.concatenate((total[..., 1:6], direct), axis=-1)
        return (total[..., :1] - rivals) / n

    draws = np.random.default_rng(814002).integers(16, size=(4096, 2, 16))
    draws[:, 1] += 16
    weight = np.zeros((4096, 32), np.int64)
    np.add.at(weight, (np.arange(4096)[:, None], draws.reshape(4096, 32)), 1)
    delta = lead(columns.sum(axis=1))
    interval = np.quantile(lead(weight @ columns), (0.025, 0.975), axis=1)
    return delta, interval.transpose(1, 2, 0)


def metrics(truth, target, h):
    """Score two displays per reporter, but count each state only once."""
    states, amount = h["states"], h["amount"]
    for name, x, shape, lo, hi in (
        ("truth", truth, (1024, 8), 0, 3),
        ("target", target, (32, 4, 2), 6, 7),
        ("states", states, (1024, 8, 25), 0, 3),
        ("amount", amount, (2, 2, 32, 4, 2, 2, 22), 6, 7),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "iu"
            or (x < lo).any()
            or (x > hi).any()
        ):
            raise ValueError(name)
    by_pair = _by_pair(truth.astype(np.int64), target, states.astype(np.int64), amount)
    counts = by_pair.sum(axis=2)
    n = truth.size * 2
    delta, interval = _comparisons(by_pair, n)
    positive = interval[..., 0] > 0
    improved = (delta[:, :2] >= (0.03, 0.005)).all(axis=1) & positive[:, :2].all(axis=1)
    internal = (
        improved & (delta[:, 2:] >= 0.02).all(axis=1) & positive[:, 2:].all(axis=1)
    )
    return {
        "byPair": by_pair,
        "counts": counts,
        "rate": counts / n,
        "stateCounts": (states == truth[..., None]).sum(axis=(0, 1), dtype=np.int64),
        "delta": delta,
        "interval": interval,
        "improved": improved,
        "internal": internal,
    }
