"""Exact current-source beliefs and supervised EM for noisy field histories."""

import numpy as np


def _binary(x, shape):
    x = np.asarray(x)
    if x.shape != shape or not np.all((x == 0) | (x == 1)):
        raise ValueError(f"Expected binary records of shape {shape}")
    return x


def _misses(old, recent):
    old = np.asarray(old)
    if old.ndim != 3 or not len(old) or old.shape[2] < 2:
        raise ValueError("Expected [batch,8,width] with width >= 2")
    b, _, w = old.shape
    before = _binary(old, (b, 8, w))
    after = _binary(recent, (b, 2, w))
    return 8 - before.sum(1, dtype=np.intp), 2 - after.sum(1, dtype=np.intp)


def _likelihood(n, rate):
    # Observations are specific binary events, not a binomial count.
    failures = np.arange(n + 1)
    return (rate**failures) * ((1.0 - rate) ** (n - failures))


def _other(mass):
    """Sum over the other columns in O(width) without subtractive cancellation."""
    out = np.zeros_like(mass)
    out[:, 1:] = np.cumsum(mass[:, :-1], axis=1)
    out[:, :-1] += np.cumsum(mass[:, :0:-1], axis=1)[:, ::-1]
    return out


def posterior(old, recent, keep, params):
    """P(current source | both histories, exact membership), one row per field.

    In a reliability class the past source is uniform. A change chooses one
    of the other W-1 columns uniformly. The uniform factor 1/W cancels only
    after the unnormalized class likelihoods have been combined.
    """
    past, now = _misses(old, recent)
    mask = _binary(keep, past.shape)
    params = np.asarray(params, dtype=np.float64)
    if (
        params.shape not in ((1, 3), (2, 3))
        or not np.all((params >= 0) & (params <= 1))
        or abs(params[:, 0].sum() - 1.0) > 1e-10
    ):
        raise ValueError("Expected normalized [weight, rate, change] rows")
    joint = np.zeros_like(past, dtype=np.float64)
    for weight, rate, change in params:
        if weight == 0:
            continue
        score = _likelihood(8, rate)[past]
        if change:
            score = (1.0 - change) * score + (change / (past.shape[1] - 1)) * _other(
                score
            )
        joint += weight * score * _likelihood(2, rate)[now]
    joint *= mask
    mass = joint.sum(axis=1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("No current source is consistent with the observations")
    return joint / mass


def fit(old, recent, truth, mixed=True):
    """Fit [weight, rate, change] by 24 EM steps with Beta(2,2) MAP smoothing.

    Only the current source is labeled. Exact observations of its membership
    add no information conditional on that label. Hidden variables are
    the reliability class and the past source.
    """
    past, now = _misses(old, recent)
    b, w = past.shape
    truth = np.asarray(truth)
    if (
        truth.shape != (b,)
        or truth.dtype.kind not in "iu"
        or np.any((truth < 0) | (truth >= w))
    ):
        raise ValueError("Expected a valid current source index per row")
    fixed = truth[:, None] == np.arange(w)
    failures = past + now[np.arange(b), truth, None]
    params = np.array(
        [[0.5, 0.05, 0.18], [0.5, 0.31, 0.60]] if mixed else [[1.0, 0.15, 0.33]],
        dtype=np.float64,
    )
    resp = np.empty((len(params), b, w), dtype=np.float64)
    for _ in range(24):
        for k, (weight, rate, change) in enumerate(params):
            transition = np.where(fixed, 1 - change, change / (w - 1))
            resp[k] = weight * transition * _likelihood(10, rate)[failures]
        resp /= resp.sum(axis=(0, 2), keepdims=True)
        counts = resp.sum(axis=(1, 2))
        params[:, 0] = (counts + 1) / (b + len(params))
        params[:, 1] = (np.einsum("kbw,bw->k", resp, failures) + 1) / (10 * counts + 2)
        params[:, 2] = (np.einsum("kbw,bw->k", resp, ~fixed) + 1) / (counts + 2)
    return params
