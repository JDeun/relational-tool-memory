"""R7963. Cross-fit the expected advantage of checking the earlier record."""

import numpy as np
from rtm_repair_memointent_policy import sign
from rtm_repair_memoreviseorder_policy import RATES, law


def _features(margins, i, j):
    # Inputs already select the pre-call profile. No other version is read.
    m, d, e = np.moveaxis(margins, -1, 0)
    a = ((1 + i) / 14)[:, None, None, None, None]
    b = ((1 + j) / 14)[:, None, None, None, None]
    a, b = np.broadcast_arrays(a, b, m)[:2]
    return np.stack(
        (
            a,
            b,
            abs(m),
            abs(d),
            abs(e),
            a * abs(d),
            b * abs(e),
            m * d,
            m * e,
            sign(m) != sign(m - d),
            sign(m) != sign(m - e),
            a * m * d,
            b * m * e,
        ),
        axis=-1,
    )


def _training(v, i, j):
    # Marginalize truth and environment conditional on the same audits
    # and observed versions. Tool and ordering weights are uniform.
    old, recent = RATES.T
    audits = law(12, old)[i] * law(12, recent)[j] / len(RATES)
    mass = np.zeros((len(i), 1, 1, 2, 2))
    advantage = np.zeros_like(v, dtype=float)
    for t, h, b in np.ndindex(2, 2, 2):
        probability = (
            (old if h != t else 1 - old) * (recent if b != t else 1 - recent) / 2
        )
        w = (audits @ probability)[:, None, None]
        mass[..., h, b] += w
        advantage[..., h, b] += w * ((1 - 2 * t) / 2) * (v[..., t, b] - v[..., h, t])
    return np.broadcast_to(mass, v.shape), advantage / mass


def _weights(x, y, w):
    # Compute the two fits from a shared, training-only centered Gram matrix.
    w = w / w.sum()
    y_mean = w @ y
    delta = x - x[0]
    shift = w @ delta
    mean = x[0] + shift
    delta -= shift
    scale = np.sqrt(w @ (delta * delta))
    inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale > 1e-12)
    delta *= inv
    gram = delta.T @ (w[:, None] * delta) + 0.01 * np.eye(13)
    rhs = delta.T @ (w * (y - y_mean))
    weights = np.zeros((2, 14))
    for row, n in enumerate((13, 7)):
        raw = np.linalg.solve(gram[:n, :n], rhs[:n]) * inv[:n]
        weights[row, 0] = y_mean - mean[:n] @ raw
        weights[row, 1 : n + 1] = raw
    return weights


def fit(m, vote):
    """Return old-slot tickets and raw coefficients for full and reduced rules."""
    m, vote = np.asarray(m, dtype=float), np.asarray(vote, dtype=float)
    if m.shape != (3, 64, 2, 2, 2, 3) or not np.isfinite(m).all():
        raise ValueError("Expected finite full margins and two signed differences")
    if vote.shape != m.shape[:-1] or not np.isin(vote, [-1, 0, 1]).all():
        raise ValueError("Invalid reader votes")
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    x = _features(m[profile], i, j)
    mass, y = _training(vote[profile], i, j)
    choice = np.empty((*y.shape, 2), dtype=np.int8)
    weights = np.empty((4, 2, 14))
    for fold in range(4):
        held = np.arange(64) // 16 == fold
        weights[fold] = _weights(
            x[:, ~held].reshape(-1, 13), y[:, ~held].ravel(), mass[:, ~held].ravel()
        )
        pred = x[:, held] @ weights[fold, :, 1:].T + weights[fold, :, 0]
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite check advantage")
        choice[:, held] = 1 + sign(pred)
    return choice, weights
