"""R5650. Calibrate movement from the recent forecast using a centered check."""

import numpy as np
from rtm_carry_online_budget_confirmation_source_switch_fit import FIELDS, GUARD


def _block(counts, d, offset, gap):
    row_weight = counts.sum(2)
    n = row_weight.sum(1, keepdims=True)
    if not (n >= 2).all():
        raise ValueError("At least two confirmations per draw are required")
    a = (row_weight @ (d**2).T) / n
    b = np.zeros_like(a)
    second = np.zeros_like(a)
    if gap > 0:
        average_d = (row_weight @ d.T) / n
        average_z = counts[:, :, 1].sum(1, keepdims=True) / n
        scale = n / (n - 1) / gap
        # Each bin represents repeated copies of a single pseudo-value.
        # Reuse one draw-by-row buffer across both bit outcomes and heads.
        h = np.empty_like(row_weight)
        for bit in (0, 1):
            factor = scale * (bit - average_z)
            freq = counts[:, :, bit]
            for j, delta in enumerate(d):
                np.subtract(delta, average_d[:, j : j + 1], out=h)
                h *= factor
                h += offset[j]
                b[:, j] += np.einsum("ij,ij->i", freq, h)
                np.square(h, out=h)
                second[:, j] += np.einsum("ij,ij->i", freq, h)
        b /= n
        second /= n
    se = np.sqrt(np.maximum(0, second - b**2) / (n - 1))
    if not (np.isfinite(b).all() and np.isfinite(se).all()):
        raise ArithmeticError("Nonfinite centered moments")

    def strength(numerator):
        ratio = np.divide(numerator, a, out=np.zeros_like(a), where=a > 0)
        return np.clip(ratio, 0, 1)

    return np.stack((a, b, se, strength(b - GUARD * se), strength(b)), axis=-1)


def estimate(draws, recent, candidates, fitted):
    """Return [*draw axes, candidate, field] for the R5649 strength rule.

    Only the fitted rate gap enters. Under balanced classes and a correct gap,
    the sample covariance recovers the cross moment without a fitted midpoint.
    The standard error uses empirical pseudo-values, conditional on the fit.
    Nonpositive gaps disable movement and leave B and its error at zero.
    """
    draws = np.asarray(draws)
    recent, candidates, fitted = (
        np.asarray(x, dtype=float) for x in (recent, candidates, fitted)
    )
    if (
        draws.ndim < 2
        or draws.shape[-1] != 2
        or draws.shape[-2] == 0
        or draws.dtype.kind not in "iu"
        or (draws < 0).any()
        or recent.shape != (draws.shape[-2],)
        or candidates.ndim != 2
        or not len(candidates)
        or candidates.shape[1:] != recent.shape
        or fitted.shape != (2,)
        or any(not ((x >= 0) & (x <= 1)).all() for x in (recent, candidates, fitted))
    ):
        raise ValueError(
            "Expected integer frequencies, aligned forecasts and two rates"
        )
    d = candidates - recent
    offset = d * (0.5 - recent)
    gap = fitted[1] - fitted[0]
    counts = draws.reshape(-1, len(recent), 2)
    values = np.empty((len(counts), len(candidates), len(FIELDS)))
    batch = max(1, 262144 // len(recent))
    for pos in range(0, len(counts), batch):
        section = slice(pos, pos + batch)
        values[section] = _block(counts[section].astype(float), d, offset, gap)
    return values.reshape(*draws.shape[:-2], len(candidates), len(FIELDS))
