"""Independently align the 24 reader paths, count answers and test adoption gates."""

import numpy as np

eq = np.testing.assert_array_equal


def paths(raw):
    """Construct every reader for each observable cause and selected source."""
    pred, legacy = raw["pred"], raw["legacy"]
    for values, shape in ((pred, (3, 10, 3, 16, 16)), (legacy, (6, 3, 16, 16))):
        if (
            values.shape != shape
            or values.dtype != np.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid measured reader scores")
    out = np.empty((24, 3, 3, 16, 16), np.float32)
    for bank, other in enumerate((1, 0, 2)):
        out[:10, bank] = pred[bank]
        out[10, bank] = out[12, bank] = pred[2, 0]
        out[11, bank] = pred[other, 0]
        out[13, bank] = pred[bank, 0, ::-1]
        out[14:20, bank] = legacy
        out[20:22, bank] = pred[2, 3:5]
        out[22:24, bank] = pred[:2, 0]
    return out


def contexts(scores, ticks, cause, prior, truth, labels):
    """Pool the two site copies and average the twins at each context."""
    n = len(truth)
    eq(scores.shape, (2, 24, 3, 3, 16, 16))
    eq(truth.shape, (n, 2, 32))
    eq(labels.shape, (16, 16, 2))
    if (
        not n
        or not np.isfinite(scores).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Invalid reader or target inputs")
    for route in (ticks, cause, prior):
        if (
            route.shape != (n, 2, 2, 4, 32)
            or route.dtype != np.uint8
            or (route > 2).any()
        ):
            raise ValueError("Invalid bank or source index")
        # All predictions depend on the phase only through these routes.
        eq(route[..., :2, :], route[..., 2:, :])
    hard, bank, past = (route[..., 1, :] for route in (ticks, cause, prior))
    site = np.arange(32) % 16
    side = (truth[:, None] < 0).astype(np.intp)
    same = labels[..., 0] == labels[..., 1]
    out = np.empty((2, 2, 24, n, 16))
    totals = np.empty((2, 2, 24, 2), np.int64)
    for model, arm in np.ndindex(2, 24):
        choice = past if arm == 12 else hard
        correct = (scores[model, arm, ..., None] > 0) == labels
        hits = correct.sum(-2)[bank, choice, site, side]
        stable = (correct[..., 0] & same).sum(-1)[bank, choice, site]
        totals[model, :, arm, 0] = stable.sum((0, 2, 3))
        totals[model, :, arm, 1] = (hits - stable).sum((0, 2, 3))
        out[model, :, arm] = (
            (hits[..., :16] + hits[..., 16:]).mean(2).transpose(1, 0, 2)
        )
    eq(totals.sum(-1), 2 * out.sum((-1, -2)))
    return out, totals


def masks(gain, ci, restored):
    eq(gain.shape, (2, 2, 24))
    eq(ci.shape, (*gain.shape, 2))
    eq(np.shape(restored), ())
    if (
        not np.isfinite(gain).all()
        or not np.isfinite(ci).all()
        or (ci[..., 0] > ci[..., 1]).any()
    ):
        raise ValueError("Invalid gains or intervals")
    valid = bool(restored) & (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    wins = valid & (gain[:, 0] >= 8)
    return {
        "conditioned": (valid[:, 10:12] & (gain[:, 0, 10:12] >= 1)).all(1),
        "improved": wins[:, [2, 14]].all(1),
        "direct": wins[:, 3:8].all(1),
        "superior": wins[:, 1:].all(1),
    }
