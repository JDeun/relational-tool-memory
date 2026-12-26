"""R5718. Paired bootstrap of block losses within each coupling condition."""

from numbers import Integral

import numpy as np


def bootstrap(loss, draws=5000, seed=571800):
    """Return control-minus-hidden means and marginal 95% percentile intervals.

    Input axes are condition, block, model, training seed and arm (hidden,
    jointOff, direct, twoWeights, exact, last, fixed). Each block is already
    averaged over its own evaluation episodes. The returned arrays retain
    model, training seed and control axes, with interval endpoints last.
    """
    loss = np.asarray(loss)
    if (
        loss.ndim != 5
        or loss.shape[0] != 4
        or loss.shape[1] == 0
        or loss.shape[2:] != (2, 3, 7)
        or loss.dtype.kind != "f"
        or not np.isfinite(loss).all()
    ):
        raise ValueError("Expected finite floating losses of shape [4,B,2,3,7] for B>0")
    if (
        not isinstance(draws, Integral)
        or isinstance(draws, bool)
        or draws < 1
        or not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or seed < 0
    ):
        raise ValueError("Expected positive draws and a nonnegative integer seed")

    conditions, blocks = loss.shape[:2]
    total = conditions * blocks
    loss = loss.astype(np.float64, copy=False)
    contrast = loss[..., 1:] - loss[..., :1]
    difference = contrast.mean(axis=(0, 1))
    # A single set of draw-by-condition multiplicities is applied to every
    # contrast. Avoid materializing [draw, condition, block, model, seed, arm].
    matrix = contrast.reshape(total, -1)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    means = np.empty((int(draws), *difference.shape), dtype=np.float64)
    for start in range(0, len(means), 256):
        chunk = means[start : start + 256]
        n = len(chunk)
        indexes = rng.integers(blocks, size=(n, conditions, blocks))
        indexes += blocks * np.arange(n * conditions).reshape(n, conditions, 1)
        counts = np.bincount(indexes.ravel(), minlength=n * total).reshape(n, total)
        chunk[:] = (counts.astype(np.float64) @ matrix).reshape(chunk.shape) / total
    if not np.isfinite(difference).all() or not np.isfinite(means).all():
        raise ArithmeticError("Invalid resampled differences")
    bounds = np.quantile(means, [0.025, 0.975], axis=0, method="linear")
    return difference, np.moveaxis(bounds, 0, -1)
