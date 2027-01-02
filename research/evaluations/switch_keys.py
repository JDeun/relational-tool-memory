"""Fit four post-rotation memory keys per shared key/value head."""

import numpy as np


def desired():
    """Conditional slot probabilities in red-short, red-long, blue-short, blue-long order."""
    long = ((np.arange(8, dtype=np.float64) % 4) + 0.5) / 4
    horizon = np.column_stack((1.0 - long, long))
    color = np.where(np.arange(8)[:, None] < 4, [0.9, 0.1], [0.1, 0.9])
    return (color[:, :, None] * horizon[:, None, :]).reshape(8, 4)


def _real_array(value):
    a = np.asarray(value)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Expected finite real values")
    return a.astype(np.float64, copy=False)


def fit_keys(q, normalizer, groups, scale):
    """Minimize squared logit error for each consecutive group of query heads.

    Queries and returned keys already include positional rotation. Normalizers
    are log sums of exponentials of the scaled original-token logits. Exact
    solutions assign 1/5 of total attention to the four new memories, split
    according to desired(). Shared queries can impose incompatible targets.
    The truncated SVD solve then returns a minimum-norm least-squares fit in
    the retained subspace, without guaranteeing exact attention probabilities.
    """
    q = _real_array(q)
    normalizer = _real_array(normalizer)
    scale = _real_array(scale)
    if q.ndim != 3 or q.shape[0] != 8 or not q.size:
        raise ValueError("Expected queries [8, heads, d] with nonempty dimensions")
    if normalizer.shape != q.shape[:2]:
        raise ValueError("Expected normalizers [8, heads]")
    if scale.ndim or scale <= 0:
        raise ValueError("Expected a positive scalar attention scale")
    _, heads, d = q.shape
    if (
        isinstance(groups, (bool, np.bool_))
        or not isinstance(groups, (int, np.integer))
        or groups <= 0
        or heads % int(groups)
    ):
        raise ValueError(
            "The repeat factor must be a positive integer divisor of heads"
        )
    groups = int(groups)
    offsets = np.log(0.25) + np.log(desired())
    keys = np.empty((heads // groups, 4, d), dtype=np.float64)
    for kv in range(len(keys)):
        block = slice(kv * groups, (kv + 1) * groups)
        design = q[:, block].reshape(-1, d) * scale
        target = (normalizer[:, block, None] + offsets[:, None, :]).reshape(-1, 4)
        if not np.isfinite(design).all() or not np.isfinite(target).all():
            raise ValueError("Non-finite scaled fitting system")
        keys[kv] = np.linalg.lstsq(design, target, rcond=1e-9)[0].T
    if not np.isfinite(keys).all():
        raise ValueError("Non-finite fitted memory keys")
    return keys
