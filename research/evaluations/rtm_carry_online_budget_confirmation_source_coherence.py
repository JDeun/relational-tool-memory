"""R5639. Estimate squared mean segment class from unlabeled mismatch counts."""

import numpy as np

FIELDS = ("pairMoment", "raw", "lambda")
N = 16


def estimate(counts, t, fitted):
    """Return the centered pair moment, raw estimate and clipped strength.

    The final axis of counts indexes histories. The mismatch total t is the
    only observation used from each history. All leading axes are retained.
    """
    counts, t, fitted = (np.asarray(x, dtype=float) for x in (counts, t, fitted))
    if (
        counts.ndim < 1
        or t.shape != (counts.shape[-1],)
        or not (np.isfinite(counts) & (counts >= 0)).all()
        or not ((0 <= t) & (t <= N) & (t == np.floor(t))).all()
        or fitted.shape != (2,)
        or not ((0 <= fitted) & (fitted <= 1)).all()
    ):
        raise ValueError("Invalid history weights, mismatch totals or fitted rates")
    total = counts.sum(-1)
    if not ((total > 0) & np.isfinite(total)).all():
        raise ValueError("Each draw must have positive finite mass")

    mu = fitted.mean()
    gap = fitted[1] - fitted[0]
    # Sum (X_i - mu)(X_j - mu) over ordered pairs i != j. Given segment
    # classes, independence gives gap²/4 times ((2h-N)² - N) in expectation.
    pairs = t * (t - 1) - 2 * (N - 1) * mu * t + N * (N - 1) * mu**2
    moment = (counts @ pairs) / total
    raw = np.zeros_like(moment)
    if gap > 0:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            raw = (N + 4 * moment / gap**2) / N**2
    if not np.isfinite(moment).all() or not np.isfinite(raw).all():
        raise ArithmeticError("Nonfinite coherence estimate")
    return np.stack((moment, raw, np.clip(raw, 0, 1)), axis=-1)
