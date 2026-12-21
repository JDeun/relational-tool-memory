"""Independent Gram-space reconstruction of support agreement and query features."""

import numpy as np


def _check(value, tail):
    x = np.asarray(value)
    if (
        x.shape[-len(tail) :] != tail
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Expected finite real kernels with four channels and four support rows"
        )
    return x.astype(np.float64, copy=False)


def _project(inner, center, denom):
    # Inner products with the full positive-minus-negative direction.
    # Each score is twice the centered projection divided by its squared norm.
    return np.divide(
        2 * (inner - center), denom, out=np.zeros_like(inner), where=denom > 4e-12
    ).clip(-1, 1)


def _vote(value):
    return np.where(abs(value) > 1e-12, np.sign(value), 0.0)


def features(gram):
    """Return four channels each of signed agreement, mean margin and cosine."""
    g = _check(gram, (4, 4, 4))
    # The last two columns here are products with each variant's contrast.
    products = g[..., :2] - g[..., 2:]
    contrasts = products[..., :2, :] - products[..., 2:, :]
    midpoints = (products[..., :2, :] + products[..., 2:, :]) / 2
    squared = np.diagonal(contrasts, axis1=-2, axis2=-1)
    offsets = np.diagonal(midpoints, axis1=-2, axis2=-1)
    # Score each support row with the other input's centers only.
    other = np.array([1, 0, 1, 0])
    held = _project(
        products[..., np.arange(4), other], offsets[..., other], squared[..., other]
    )
    aligned = held * np.array([1, 1, -1, -1])
    valid = (squared > 4e-12).all(-1)
    norm = np.sqrt(np.where(valid[..., None], squared, 1.0)).prod(-1)
    inner = (contrasts[..., 0, 1] + contrasts[..., 1, 0]) / 2
    cosine = np.where(valid, inner / norm, 0.0).clip(-1, 1)
    return np.concatenate([_vote(aligned).mean(-1), aligned.mean(-1), cosine], axis=-1)


def query(gram, cross):
    """Read a pooled projection and its interactions with past-only evidence."""
    g = _check(gram, (4, 4, 4))
    q = _check(cross, (4, 4))
    if g.ndim != 4 or q.ndim != 4 or g.shape[0] != q.shape[0]:
        raise ValueError(
            "Expected a batch of Gram matrices and matching ticket batches"
        )
    # Pool positive and negative centers separately before taking their contrast.
    products = g[..., :2].mean(-1) - g[..., 2:].mean(-1)
    pos = products[..., :2].mean(-1)
    neg = products[..., 2:].mean(-1)
    inner = q[..., :2].mean(-1) - q[..., 2:].mean(-1)
    x = _project(inner, ((pos + neg) / 2)[:, None], (pos - neg)[:, None])
    agree, margin, cosine = np.split(features(g)[:, None], 3, axis=-1)
    return np.concatenate([x, _vote(x), x * agree, x * margin, x * cosine], axis=-1)
