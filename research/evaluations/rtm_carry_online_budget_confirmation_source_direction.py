"""R5659. Learn the sign of experience and a linear control from paired checks."""

import numpy as np

FIELDS = ("A", "B", "se")
ROWS, REPEATS, HISTORIES, CHECKS = 2673, 64, 128, 256
LENGTHS = (32, 8, 8)


def _responses(pairs, fitted):
    pairs = np.asarray(pairs)
    fitted = np.asarray(fitted, dtype=np.float64)
    if (
        pairs.shape != (REPEATS, HISTORIES, 2)
        or pairs.dtype.kind not in "iu"
        or not ((pairs >= 0) & (pairs <= [ROWS - 1, CHECKS])).all()
        or fitted.shape != (REPEATS, 2)
        or not ((0 < fitted) & (fitted < 1)).all()
        or not (fitted[:, 0] <= fitted[:, 1]).all()
    ):
        raise ValueError(
            "Expected paired row and reply counts and ordered interior rates"
        )
    low, high = fitted[:, :1], fitted[:, 1:]
    gap = high - low
    centered = pairs[..., 1] / CHECKS - (low + high) / 2
    y = np.divide(centered, gap, out=np.zeros_like(centered), where=gap > 0)
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite standardized reply")
    return pairs[..., 0], y


def estimate(p, pairs, fitted):
    """Return signed sixteenth indices and (A, B, SE) per repeat and arm."""
    p = np.asarray(p, dtype=np.float64)
    if (
        p.ndim != 2
        or not len(p)
        or p.shape[1] != ROWS
        or not ((0 <= p) & (p <= 1)).all()
    ):
        raise ValueError("Expected arm probabilities on all count rows")
    rows, y = _responses(pairs, fitted)
    d = p[:, rows].transpose(1, 0, 2) - 0.5
    h = d * y[:, None, :]
    a = (d**2).mean(-1)
    b = h.mean(-1)
    # The independent unit is a history, not one of its repeated replies.
    se = h.std(axis=-1, ddof=1) / np.sqrt(HISTORIES)
    stats = np.stack((a, b, se), axis=-1)
    if not np.isfinite(stats).all():
        raise ArithmeticError("Nonfinite direction statistics")
    adjusted = np.abs(b) - 1.645 * se
    strength = np.divide(adjusted, a, out=np.zeros_like(a), where=a > 0)
    index = np.rint(16 * np.sign(b) * np.clip(strength, 0, 1)).astype(np.int64)
    return index, stats


def linear(grid, pairs, fitted):
    """Fit an odd four-feature ridge predictor using each repeat's own checks."""
    grid = np.asarray(grid)
    if (
        grid.shape != (ROWS, 3)
        or grid.dtype.kind not in "iuf"
        or not ((0 <= grid) & (grid <= LENGTHS) & (grid == np.floor(grid))).all()
    ):
        raise ValueError("Expected integer counts for the 32, 8, 8 layout")
    rows, y = _responses(pairs, fitted)
    x = 2.0 * grid.astype(np.float64, copy=False) / LENGTHS - 1
    design = np.column_stack((x, x.prod(axis=1)))
    sampled = design[rows]
    xt = sampled.transpose(0, 2, 1)
    weights = np.linalg.solve(xt @ sampled + np.eye(4), xt @ y[..., None])
    prediction = 0.5 + weights[..., 0] @ design.T
    if not np.isfinite(prediction).all():
        raise ArithmeticError("Nonfinite linear control")
    return np.clip(prediction, 0, 1)
