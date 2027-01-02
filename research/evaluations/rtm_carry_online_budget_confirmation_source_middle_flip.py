"""R5660. Replay a wrong middle count with all fitted parameters held fixed."""

import numpy as np

SHAPE = (33, 9, 9)
GRID = np.indices(SHAPE).reshape(3, -1).T
ROWS = len(GRID)


def _probe(p, rates, cost):
    """Match R5654's arithmetic and strict tie rule."""
    low, high = rates[:, 0, None, None], rates[:, 1, None, None]
    avg = (1 - p) * low + p * high
    denominator = avg * (1 - avg)
    if not (denominator > 0).all():
        raise ValueError("Undefined confirmation probability")
    gain = (p * (1 - p) * (high - low)) ** 2 / denominator
    return gain > cost


def audit(grid, p, fitted, law, cost):
    """Return flipped probabilities and mass of prediction and action changes.

    Integrate both indicators under the original histories' probability law.
    Reindex only the model input, never the ground truth or row masses.
    """
    grid, p = np.asarray(grid), np.asarray(p)
    fitted, law, cost = (np.asarray(v, dtype=np.float64) for v in (fitted, law, cost))
    if (
        grid.dtype.kind not in "iu"
        or not np.array_equal(grid, GRID)
        or p.shape != (64, 10, ROWS)
        or p.dtype != np.float64
        or not ((0 <= p) & (p <= 1)).all()
        or fitted.shape != (64, 2)
        or not ((0 < fitted) & (fitted < 1)).all()
        or not (fitted[:, 0] < fitted[:, 1]).all()
        or law.shape != (ROWS, 3, 2)
        or not (law >= 0).all()
        or not abs(law.sum() - 1) < 1e-12
        or cost.ndim != 0
        or not 0 <= cost < 1
    ):
        raise ValueError(
            "Expected the ordered grid, predictions, rates, population and cost"
        )
    a, b, c = grid.astype(np.intp, copy=False).T
    flip = np.ravel_multi_index((a, 8 - b, c), SHAPE)
    if not np.array_equal(flip[flip], np.arange(ROWS)):
        raise ArithmeticError("Middle-count correction failed to restore row IDs")
    mass = law.sum(1).sum(1)
    corrupt = np.empty(p.shape, dtype=np.float64)
    changed = np.empty((*p.shape[:2], 2), dtype=np.float64)
    # Two repeats at a time keep each transient probability array below 0.5 MiB.
    for start in range(0, len(p), 2):
        block = slice(start, start + 2)
        clean, wrong = p[block], corrupt[block]
        np.take(clean, flip, axis=-1, out=wrong)
        before = _probe(clean, fitted[block], cost)
        after = _probe(wrong, fitted[block], cost)
        if not np.array_equal(
            np.take(wrong, flip, axis=-1), clean
        ) or not np.array_equal(np.take(after, flip, axis=-1), before):
            raise ArithmeticError("Prediction or action failed to recover")
        for k, difference in enumerate((wrong != clean, after != before)):
            changed[block, :, k] = (difference * mass).sum(-1)
    if not (
        (changed >= 0).all()
        and (changed[..., 1] <= changed[..., 0]).all()
        and (changed[..., 0] <= 1 + 1e-12).all()
    ):
        raise ArithmeticError("Invalid probability of a changed prediction or action")
    return corrupt, changed
