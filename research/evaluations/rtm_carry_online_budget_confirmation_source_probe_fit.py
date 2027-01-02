"""R5637. Estimate attenuation using only forecasts and noisy confirmation bits."""

import numpy as np

FIELDS = ("Ahat", "Bhat", "lambda")
SIZES = (128, 2048, 32768)
REPEATS = 64


def _probabilities(values):
    x = np.asarray(values, dtype=float)
    if not ((0 <= x) & (x <= 1)).all():
        raise ValueError("Expected finite probabilities")
    return x


def sample(joint, actual, env, size, repeat):
    """Sample counts of (grid row, extra bit), marginalizing path and class."""
    joint, actual = _probabilities(joint), _probabilities(actual)
    if (
        any(
            not isinstance(v, (int, np.integer)) or isinstance(v, bool)
            for v in (env, size, repeat)
        )
        or env not in (0, 1)
        or size not in SIZES
        or not 0 <= repeat < REPEATS
        or joint.ndim != 3
        or joint.shape[0] != 4913
        or joint.shape[2] != 2
        or not abs(joint.sum() - 1) < 1e-12
        or actual.shape != (2,)
    ):
        raise ValueError("Invalid R5637 sampling law or draw index")
    law = joint.sum(axis=1) @ np.stack([1 - actual, actual], axis=1)
    rng = np.random.default_rng(np.random.SeedSequence([5637, env, size, repeat]))
    return (
        rng.multinomial(size, law.ravel()).reshape(4913, 2).astype(np.int64, copy=False)
    )


def estimate(draws, p, fitted):
    """Return [*draw axes, *head axes, Ahat/Bhat/lambda] without true labels.

    Each sampled event contributes once, including repeats of the same row.
    If the fitted response is constant, Bhat is unidentified and recorded as
    zero. A non-increasing response always disables reliance on the forecast.
    """
    draws = np.asarray(draws, dtype=float)
    p, fitted = _probabilities(p), _probabilities(fitted)
    if (
        draws.ndim < 2
        or draws.shape[-1] != 2
        or draws.shape[-2] == 0
        or not (draws >= 0).all()
        or p.ndim < 1
        or p.shape[-1] != draws.shape[-2]
        or fitted.shape != (2,)
    ):
        raise ValueError(
            "Expected counts by row and bit, aligned forecasts and two fitted rates"
        )
    n = p.shape[-1]
    counts = draws.reshape(-1, n, 2)
    total = counts.sum(-1)
    size = total.sum(-1, keepdims=True)
    if not (np.isfinite(size) & (size > 0)).all():
        raise ValueError("Each draw needs a finite positive number of observations")
    delta = p.reshape(-1, n) - 0.5
    a = (total @ (delta**2).T) / size
    gap = fitted[1] - fitted[0]
    b = np.zeros_like(a)
    strength = np.zeros_like(a)
    if gap != 0:
        centered = counts[..., 1] - total * fitted.mean()
        b = (centered @ delta.T) / size / gap
        if gap > 0:
            np.divide(b, a, out=strength, where=a > 0)
            np.clip(strength, 0, 1, out=strength)
    return np.stack((a, b, strength), axis=-1).reshape(
        *draws.shape[:-2], *p.shape[:-1], len(FIELDS)
    )
