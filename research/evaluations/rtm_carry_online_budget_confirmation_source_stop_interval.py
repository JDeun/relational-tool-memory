"""R5695. Paired, stratified environment bootstrap for continuation policies."""

from numbers import Integral

import numpy as np

GROUPS = 32
PER_GROUP = 20
N = GROUPS * PER_GROUP


def bootstrap(costs, strata, draws=4096, seed=569500):
    """Return per-draw and summarized control-minus-primary mean costs.

    Resample 20 environments with replacement inside each stratum, using
    the same row multiplicities for every backbone, seed and contrast.
    """
    costs, strata = np.asarray(costs), np.asarray(strata)
    if (
        costs.ndim != 4
        or costs.shape[0] != N
        or not costs.size
        or costs.shape[-1] < 2
        or costs.dtype != np.float64
        or not np.isfinite(costs).all()
        or strata.shape != (N,)
        or strata.dtype.kind not in "iu"
        or not ((0 <= strata) & (strata < GROUPS)).all()
        or not (
            np.bincount(strata.astype(np.intp), minlength=GROUPS) == PER_GROUP
        ).all()
        or not isinstance(draws, Integral)
        or isinstance(draws, bool)
        or draws < 1
        or not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or seed < 0
    ):
        raise ValueError(
            "Expected finite FP64 paired costs, 32 balanced strata, positive draws and a nonnegative seed"
        )

    diffs = costs[..., 1:] - costs[..., :1]
    gain = diffs.mean(axis=0)
    # Sorting stably indexes each stratum's members in their original row order.
    grouped = diffs[np.argsort(strata, kind="stable")].reshape(N, -1)
    raw = np.empty((int(draws), *gain.shape), dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    for start in range(0, len(raw), 256):
        block = raw[start : start + 256]
        n = len(block)
        positions = rng.integers(PER_GROUP, size=(n, GROUPS, PER_GROUP))
        # Count indices per (draw, stratum) without expanding the contrast axes.
        positions += PER_GROUP * np.arange(n * GROUPS).reshape(n, GROUPS, 1)
        counts = np.bincount(positions.ravel(), minlength=n * N).reshape(n, N)
        block.reshape(n, -1)[:] = (counts.astype(np.float64) @ grouped) / N
    if not np.isfinite(gain).all() or not np.isfinite(raw).all():
        raise ArithmeticError("Nonfinite resampled differences")
    lo, hi = np.quantile(raw, [0.025, 0.975], axis=0, method="linear")
    maximum = np.max(np.abs(raw - gain), axis=(1, 2, 3))
    radius = np.quantile(maximum, 0.95, method="higher")
    return raw, {
        "gain": gain,
        "lo": lo,
        "hi": hi,
        "familyLo": gain - radius,
        "familyHi": gain + radius,
    }
