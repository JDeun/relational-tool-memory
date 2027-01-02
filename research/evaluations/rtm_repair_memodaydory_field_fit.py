"""Training-only endpoint heads with nested, whole-scenario RMS calibration."""

from itertools import combinations

import numpy as np
from rtm_repair_memodaydory_site_fit import _features, _labels, _ridge, _unit


def _nested(features, targets):
    """Predict each omitted scenario and calibrate with its seven peers only."""
    n, rows, width = features.shape
    ids = np.arange(n)
    weight = np.empty((n, width), dtype=np.float64)
    score = np.empty((n, rows), dtype=np.float64)
    for outer in range(n):
        train = ids != outer
        weight[outer] = _ridge(features[train], targets[train])
        score[outer] = features[outer] @ weight[outer]

    # (outer=i, inner=j) and (outer=j, inner=i) train on the same six
    # scenarios. Reuse only the fit. Each scale sees its own inner scores.
    inner = np.zeros((n, n, rows), dtype=np.float64)
    for i, j in combinations(range(n), 2):
        train = (ids != i) & (ids != j)
        coef = _ridge(features[train], targets[train])
        inner[i, j] = features[j] @ coef
        inner[j, i] = features[i] @ coef
    off_diagonal = inner[~np.eye(n, dtype=bool)].reshape(n, (n - 1) * rows)
    rms = np.sqrt(np.mean(off_diagonal**2, axis=1))
    return score, weight, rms


def heads(earlier, current, truth):
    """Read current states, endpoint trends and pair agreement in scenario order.

    Each row of weight holds the raw level coefficients. The three columns
    of scales are the RMS of the corresponding 56, 56 and 28 inner scores.
    A zero scale stays zero. Scores are returned before any rescaling.
    """
    if (
        not isinstance(current, np.ndarray)
        or current.shape[:2] != (8, 8)
        or not isinstance(earlier, np.ndarray)
        or earlier.shape != current.shape
        or earlier.dtype not in (np.float32, np.float64)
        or not np.isfinite(earlier).all()
    ):
        raise ValueError("Expected matching states [8,8,width] in scenario order")
    level, pairs = _features(current)
    trend = _unit(level - _unit(earlier.astype(np.float64, copy=False)))
    individual, same = _labels(truth, current.shape[:2])
    answer, weight, a = _nested(level, individual)
    motion, _, b = _nested(trend, individual)
    relation, _, c = _nested(pairs, same)
    result = {
        "level": answer,
        "trend": motion,
        "relation": relation,
        "weight": weight,
        "scales": np.column_stack((a, b, c)),
    }
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ArithmeticError("Nonfinite nested score or weight")
    return result
