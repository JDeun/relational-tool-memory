"""R8132 scoring of pre-review state probabilities and single-bit corrections."""

import numpy as np

_ROWS = (1024, 8)
_ARMS = (*_ROWS, 6)


def _validate(truth, shared, h):
    for name, x, shape, high in (
        ("truth", truth, _ROWS, 3),
        ("shared", shared, (1024,), 1),
        ("obs", h["obs"], (*_ROWS, 2), 1),
        ("pre", h["pre"], _ARMS, 3),
        ("choice", h["choice"], _ARMS, 1),
        ("review", h["review"], _ARMS, 1),
        ("paths", h["paths"], _ARMS, 3),
    ):
        if (
            x.shape != shape
            or x.dtype.kind not in "biu"
            or (x < 0).any()
            or (x > high).any()
        ):
            raise ValueError(name)
    if not (shared == 0).any() or not (shared == 1).any():
        raise ValueError("Expected both generating hypotheses")
    for name, shape in (
        ("common", (1024,)),
        ("belief", _ARMS),
        ("posterior", (*_ARMS, 4)),
    ):
        x = h[name]
        if (
            x.shape != shape
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
            or (x > 1).any()
        ):
            raise ValueError(name)
    if not np.allclose(h["posterior"].sum(-1), 1, rtol=0, atol=1e-12):
        raise ValueError("Unnormalized posterior")
    bit = (truth.astype(np.int64)[..., None] & np.array([2, 1])) != 0
    revealed = np.take_along_axis(bit, h["choice"].astype(np.int64), axis=-1)
    if not np.array_equal(revealed, h["review"]):
        raise ValueError("Review does not reveal the chosen service bit")
    return bit


def _gain(loss):
    return loss[..., 1:3].min(-1) - loss[..., 0]


def metrics(truth, shared, h):
    """Group rows are independent, shared and pooled. Positive gain favors mixing."""
    bit = _validate(truth, shared, h)
    probability = np.take_along_axis(
        h["posterior"], truth.astype(np.int64)[..., None, None], axis=-1
    )[..., 0]
    if (probability <= 0).any():
        raise ValueError("Expected positive pre-review probability for each true state")
    loss = -np.log(probability)
    before = h["pre"] == truth[..., None]
    after = h["paths"] == truth[..., None]
    changed = np.stack((before, after, ~before & after, before & ~after), axis=-1)
    predicted = (h["pre"].astype(np.int64)[..., None] & np.array([2, 1])) != 0
    rejected = predicted != h["obs"][:, :, None, :]
    justified = rejected & (predicted == bit[:, :, None, :])
    reports = np.stack((rejected, justified), axis=-1)
    groups = (shared == 0, shared == 1, np.ones(1024, dtype=bool))
    n = np.array([g.sum() * 8 for g in groups], np.int64)
    nll = np.stack([loss[g].mean(axis=(0, 1)) for g in groups])
    correction = np.stack([changed[g].sum(axis=(0, 1), dtype=np.int64) for g in groups])
    rejections = np.stack([reports[g].sum(axis=(0, 1), dtype=np.int64) for g in groups])
    delta = _gain(nll)
    # Keep 32 cohorts and all their reporters together per provider.
    by_pair = loss.reshape(32, 32, 8, 6).mean(axis=(1, 2))
    draws = np.random.default_rng(813102).integers(32, size=(4096, 32))
    interval = np.quantile(_gain(by_pair[draws].mean(axis=1)), (0.025, 0.975))
    improved = (delta[2] >= 0.005) & (interval[0] > 0) & (delta[:2] >= -0.01).all()
    return {
        "n": n,
        "nll": nll,
        "accuracy": correction[..., :2] / n[:, None, None],
        "rejections": rejections,
        "correction": correction,
        "byPair": by_pair,
        "delta": delta,
        "interval": interval,
        "improved": np.asarray(improved),
    }
