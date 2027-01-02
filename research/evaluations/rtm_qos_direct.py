"""History-only probe design and batched log-latency estimators.

Rows in the batch are independent. Observations may contain only the two
requested probes, never the four current targets. The factor estimator fits
a rolling local rank-three model and infers the new row by ridge regression.
It does not reproduce AMF's adaptive incremental training procedure.
"""

from itertools import combinations

import numpy as np

_PAIRS = np.asarray(list(combinations(range(8), 2)), dtype=np.intp)
_RIDGE = 0.25


def _standardize(centered):
    scale = np.sqrt(np.mean(centered**2, axis=1))
    # Suppress numerical variance from subtracting nearly equal log times.
    scale = np.where(scale > 32 * np.finfo(float).eps, scale, 0.0)
    z = np.divide(
        centered, scale[:, None], out=np.zeros_like(centered), where=scale[:, None] > 0
    )
    return z, scale


def _past(h):
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 3 or h.shape[1:] != (12, 12):
        raise ValueError("history shape must be [batch, 12 times, 12 services]")
    if np.isinf(h).any() or np.any(np.isfinite(h).sum(axis=1) < 9):
        raise ValueError(
            "use nan for missing values and at least nine observations per service"
        )
    mean = np.nanmean(h, axis=1)
    centered = np.where(np.isnan(h), 0.0, h - mean[:, None])
    z, scale = _standardize(centered)
    return h, mean, centered, z, scale


def _cov(z):
    return z.swapaxes(1, 2) @ z / z.shape[1]


def choose(h):
    """Choose two of the eight probe columns by normalized variance reduction.

    For each target contrast d, maximize the sum of
    cov(d,p) (cov(p,p) + .25 I)^(-1) cov(p,d) / var(d)
    over the 28 pairs of standardized probe columns p. Mean imputation is
    done before computing contrasts. Constant columns contribute zero.
    """
    _, _, centered, z, _ = _past(h)
    d, _ = _standardize(centered[:, :, [0, 2]] - centered[:, :, [1, 3]])
    p = z[:, :, 4:]
    c = _cov(p)
    cross = d.swapaxes(1, 2) @ p / p.shape[1]
    i, j = _PAIRS.T
    # Closed form of the regularized 2x2 inverse, batched over all pairs.
    a, b, r = c[:, i, i] + _RIDGE, c[:, j, j] + _RIDGE, c[:, i, j]
    u, v = cross[:, :, i], cross[:, :, j]
    numer = (u * u * b[:, None] + v * v * a[:, None] - 2 * r[:, None] * u * v).sum(
        axis=1
    )
    gain = numer / (a * b - r * r)
    return _PAIRS[np.argmax(gain, axis=1)]


def _responses(cov, cols, valid, delta, neighbor=False):
    n = np.arange(len(cols))[:, None, None]
    cross = cov[n, np.arange(4)[None, :, None], cols[:, None, :]] * valid[:, None, :]
    if neighbor:
        strongest = np.argmax(np.abs(cross), axis=2, keepdims=True)
        return np.take_along_axis(cross * delta[:, None, :], strongest, axis=2)[
            ..., 0
        ] / (1 + _RIDGE)
    gram = cov[n, cols[:, :, None], cols[:, None, :]]
    gram = gram * (valid[:, :, None] & valid[:, None, :])
    weights = np.linalg.solve(gram + _RIDGE * np.eye(2), delta[..., None])
    return (cross @ weights)[..., 0]


def predict(h, indices, observed):
    """Estimate four current target logs given history and two revealed probes.

    indices are distinct integers from 0 through 7, indexing h's last eight
    columns. A missing probe value contributes nothing. With no usable probe
    the three conditional estimators return the historical means.
    """
    h, mean, _, z, scale = _past(h)
    n = len(h)
    idx = np.asarray(indices)
    obs = np.asarray(observed, dtype=np.float64)
    if (
        idx.shape != (n, 2)
        or idx.dtype.kind not in "iu"
        or np.any((idx < 0) | (idx > 7))
        or np.any(idx[:, 0] == idx[:, 1])
    ):
        raise ValueError("expected two distinct probe indices in 0..7 per example")
    if obs.shape != (n, 2) or np.isinf(obs).any():
        raise ValueError("expected two probe logs or nan per example")
    # In a tie for strongest neighbor prefer the lower probe index.
    order = np.argsort(idx, axis=1)
    cols = np.take_along_axis(idx, order, axis=1).astype(np.intp) + 4
    obs = np.take_along_axis(obs, order, axis=1)
    sigma = np.take_along_axis(scale, cols, axis=1)
    valid = np.isfinite(obs) & (sigma > 0)
    delta = np.divide(
        obs - np.take_along_axis(mean, cols, axis=1),
        sigma,
        out=np.zeros_like(obs),
        where=valid,
    )

    target = h[:, :, :4]
    end = 11 - np.argmax(np.isfinite(target[:, ::-1]), axis=1)
    last = target[np.arange(n)[:, None], end, np.arange(4)]
    median = np.nanmedian(target, axis=1)
    recent = target[:, -3:]
    recent = np.where(np.isnan(recent).all(axis=1)[:, None], median[:, None], recent)

    # L = V_3 diag(s_3)/sqrt(T) is the service loading matrix. Conditioning
    # LL' on the observed probes is equivalent to solving for the current
    # three latent factors with ridge and mapping them back to target logs.
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    loading_t = s[:, :3, None] * vt[:, :3] / np.sqrt(z.shape[1])
    rank_three = loading_t.swapaxes(1, 2) @ loading_t
    corr = _cov(z)
    results = {"last": last, "median": median, "recent": np.nanmedian(recent, axis=1)}
    for key, mat in (("neighbor", corr), ("factor", rank_three), ("ridge", corr)):
        pred = _responses(mat, cols, valid, delta, neighbor=key == "neighbor")
        results[key] = mean[:, :4] + scale[:, :4] * pred
    if not all(np.isfinite(v).all() for v in results.values()):
        raise ValueError("nonfinite log prediction")
    return results
