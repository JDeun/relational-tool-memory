"""One-step value of a paid mismatch bit, delivered after the current action."""

import numpy as np


def _real(x):
    x = np.asarray(x)
    if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError("Expected finite real numbers")
    return x.astype(np.float64, copy=False)


def _mean(x):
    x = _real(x)
    if not x.ndim or x.shape[-1] != 2 or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected probabilities for two sources")
    return x


class Bank:
    """Uniform frozen bank of nonnegative paired contribution magnitudes.

    With independent fair signs the mean absolute combined evidence conditional
    on its two magnitudes equals their maximum. This assumes the bank represents
    the next request. Neither future requests nor their rewards are inputs.
    """

    def __init__(self, a, b):
        a, b = _real(a), _real(b)
        if (
            a.ndim != 1
            or a.shape != b.shape
            or not a.size
            or (a < 0).any()
            or (b < 0).any()
        ):
            raise ValueError("Expected matching nonempty nonnegative vectors")
        # For scales x and y, take B*y below A/B = y/x and A*x above.
        # Zero B sorts last, including rows where both terms are zero.
        with np.errstate(over="ignore"):
            ratio = np.divide(a, b, out=np.full_like(a, np.inf), where=b > 0)
        order = np.argsort(ratio, kind="stable")
        self._ratio = ratio[order]
        self._left = np.r_[0.0, np.cumsum(b[order] / a.size)]
        self._right = np.r_[np.cumsum(a[order[::-1]] / a.size)[::-1], 0.0]

    def value(self, mean):
        """Return E max(A |1-2u|, B |1-2v|) over the final source axis."""
        scale = np.abs(1.0 - 2.0 * _mean(mean))
        x, y = scale[..., 0], scale[..., 1]
        threshold = np.divide(y, x, out=np.full_like(y, np.inf), where=x > 0)
        i = np.searchsorted(self._ratio, threshold, side="right")
        return x * self._right[i] + y * self._left[i]


def gains(mean, variance, prior, bank, *, rho=95 / 96):
    """Expected reductions in two-source mean Brier loss and reward shortfall.

    Each source has an independent posterior over a Bernoulli mismatch rate.
    A bit about one source shifts its mean m by v/m for a mismatch and by
    -v/(1-m) for a match, with v its posterior variance. Before the next
    decision each posterior resets to a prior of the given mean with
    probability 1-rho. The variance of the resulting predictive mean gives
    the Brier improvement. A certain bit carries zero information.

    Returns two float64 arrays shaped like mean (..., 2). Prior means may be
    scalar or broadcast to that shape. Reward uses the fixed symmetric bank
    and an optimal sign decision under this model, with no inspection fee.
    Invalid probabilities, dimensions and impossible variances raise ValueError.
    """
    m, v = _mean(mean), _real(variance)
    prior = np.broadcast_to(_real(prior), m.shape)
    rho = _real(rho)
    if rho.ndim or not 0 <= rho <= 1 or np.any((prior < 0) | (prior > 1)):
        raise ValueError("Invalid persistence or prior probability")
    bound = m * (1.0 - m)
    if v.shape != m.shape or np.any(v < 0) or np.any(v > bound + 1e-14):
        raise ValueError("Invalid variance of a probability")
    v = np.minimum(v, bound)
    frac = np.divide(v, bound, out=np.zeros_like(m), where=bound > 0)
    brier = 0.5 * rho**2 * v * frac
    next_mean = rho * m + (1.0 - rho) * prior
    # Evaluate the common no-check state and both replies to each check at
    # once. The ratio v/[m(1-m)] also handles impossible reply branches.
    states = np.broadcast_to(next_mean[..., None, :], (*m.shape[:-1], 5, 2)).copy()
    for j in range(2):
        step = rho * frac[..., j]
        states[..., 1 + 2 * j, j] += step * (1.0 - m[..., j])
        states[..., 2 + 2 * j, j] -= step * m[..., j]
    value = bank.value(np.clip(states, 0.0, 1.0))
    change = value[..., 1:] - value[..., :1]
    gain = m * change[..., ::2] + (1.0 - m) * change[..., 1::2]
    # Convexity makes negative differences possible only up to roundoff.
    return brier, 0.21375 * np.maximum(gain, 0.0)
