"""R5649. Estimate movement from the recent forecast toward each full forecast."""

import numpy as np

FIELDS = ("A", "B", "se", "lambda", "unguarded")
GUARD = 1.645


def estimate(draws, recent, candidates, fitted):
    """Return [*draw axes, candidate, field] using row-by-bit frequencies only.

    A non-increasing confirmation rate disables all movement and leaves B
    and its standard error at zero. Each draw must contain at least two bits.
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

    rows = len(recent)
    counts = draws.astype(float).reshape(-1, rows, 2)
    total = counts.sum(2)
    n = total.sum(1, keepdims=True)
    if not (n >= 2).all():
        raise ValueError("At least two confirmations per draw are required")
    d = candidates - recent
    a = (total @ (d**2).T) / n
    b = np.zeros_like(a)
    se = np.zeros_like(a)
    gap = fitted[1] - fitted[0]
    if gap > 0:
        # Flatten row and bit together. This avoids a tensor carrying both
        # the draw and candidate axes alongside every observation.
        label = (np.arange(2) - fitted.mean()) / gap + 0.5
        terms = (d[..., None] * (label - recent[:, None])).reshape(len(d), -1)
        freq = counts.reshape(-1, rows * 2)
        b = (freq @ terms.T) / n
        second = (freq @ (terms**2).T) / n
        se = np.sqrt(np.maximum(0, second - b**2) / (n - 1))
        if not (np.isfinite(b).all() and np.isfinite(se).all()):
            raise ArithmeticError("Nonfinite confirmation moments")

    def strength(numerator):
        ratio = np.divide(numerator, a, out=np.zeros_like(a), where=a > 0)
        return np.clip(ratio, 0, 1)

    values = np.stack((a, b, se, strength(b - GUARD * se), strength(b)), axis=-1)
    return values.reshape(*draws.shape[:-2], len(candidates), len(FIELDS))
