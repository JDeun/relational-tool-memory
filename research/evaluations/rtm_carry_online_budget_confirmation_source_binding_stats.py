"""Matched, stratified inference on the independent R5667 provider configurations."""

import numpy as np

DRAWS = 4096
STRATA = 128
N = 2048
FIELDS = ("before", "selectedWithCost")


def intervals(gains):
    """Shared draws across seeds, methods and losses. No replication by seed."""
    gains = np.asarray(gains, dtype=np.float64)
    if gains.shape != (N, 3, 5, 2) or not np.isfinite(gains).all():
        raise ValueError("Expected 2048 matched episodes, 3 seeds and 5 controls")
    rng = np.random.default_rng(5667)
    result = np.empty((DRAWS, *gains.shape[1:]))
    grid = np.arange(STRATA)[None, :, None]
    for start in range(0, DRAWS, 64):
        draws = rng.integers(16, size=(64, STRATA, 16)) * STRATA + grid
        offset = np.arange(64)[:, None, None] * N
        counts = np.bincount((offset + draws).ravel(), minlength=64 * N).reshape(64, N)
        np.testing.assert_array_equal(counts.reshape(64, 16, STRATA).sum(1), 16)
        means = counts.astype(float) @ gains.reshape(N, -1) / N
        result[start : start + 64] = means.reshape(64, *gains.shape[1:])
    return np.moveaxis(np.quantile(result, [0.025, 0.975], axis=0), 0, -1), result


def gates(ci):
    if (
        ci.shape != (3, 5, 2, 2)
        or not np.isfinite(ci).all()
        or not (ci[..., 0] <= ci[..., 1]).all()
    ):
        raise ValueError("Wrong paired intervals")
    # All gains are control minus grouped, so the upper bound of excess loss
    # for grouped is the negative of the lower bound of gain.
    return {
        "usesRelation": bool((ci[:, :3, :, 0] > 0).all()),
        "closeToDirect": bool((ci[:, 4, :, 0] > -0.005).all()),
        "beatsDirect": bool((ci[:, 4, :, 0] > 0).all()),
    }


def compare(before, after, spent, choice, y):
    if (
        any(
            x.shape != (N, 3, 6) or not ((0 <= x) & (x <= 1)).all()
            for x in (before, after, spent)
        )
        or y.shape != (N,)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid sealed predictions or binary targets")
    if (
        choice.shape != before.shape
        or not np.isin(choice, [0, 1, 2]).all()
        or not np.array_equal(spent == 0, choice == 0)
    ):
        raise ValueError("Invalid action or payment")
    target = y[:, None, None]
    losses = np.stack(((before - target) ** 2, (after - target) ** 2 + spent), axis=-1)
    gains = losses[:, :, 1:] - losses[:, :, :1]
    ci, draws = intervals(gains)
    return {
        **gates(ci),
        "mean": losses.mean(0).tolist(),
        "gain": gains.mean(0).tolist(),
        "interval": ci.tolist(),
        "actionCounts": np.stack([(choice == a).sum(0) for a in range(3)], -1).tolist(),
    }, {"losses": losses, "gains": gains, "draws": draws, "interval": ci}
