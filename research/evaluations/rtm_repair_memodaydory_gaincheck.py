"""Independent exact gain bounds via bipartite matching of conflicting requests."""

from fractions import Fraction

import numpy as np


def _events(scores, yes):
    base = 0
    gains, losses = [], []
    for i, ((a, b), labels) in enumerate(zip(scores, yes, strict=True)):
        x, y = Fraction(float(a)), Fraction(float(b))
        gap = abs(x - y)
        for value, other, label in ((x, y, labels[0]), (y, x, labels[1])):
            correct = (value > 0) == bool(label)
            base += correct
            if not gap:
                continue
            slope = (value - other) / 2
            root = -value / slope
            # Increasing scores switch after the root, decreasing ones at it.
            # Lexicographic order puts the closed event before the open event.
            strict = slope > 0
            attainable = 0 <= root < 1 if strict else 0 < root <= 1
            if attainable:
                (losses if correct else gains).append((i, gap, (root, strict)))
    return base, gains, losses


def _unmatched(gains, losses, ordered):
    """Maximize new hits minus lost hits when one gain can force several losses.

    Active gain events ask for lower bounds. Avoided losses impose upper
    bounds. A conflict occurs precisely when one lower bound forces a loss.
    Any conflict-free requests are feasible by taking prefix maxima of the
    lower bounds, nudging open endpoints up within the next nonempty gap.
    By Konig's theorem, the minimum number of unmet requests is the size
    of a maximum bipartite matching. Each request counts one answer.
    """
    graph = [
        [
            j
            for j, loss in enumerate(losses)
            if ordered(gain, loss) and gain[2] >= loss[2]
        ]
        for gain in gains
    ]
    mate = {}

    def augment(i, seen):
        for j in graph[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in mate or augment(mate[j], seen):
                mate[j] = i
                return True
        return False

    for i in range(len(graph)):
        augment(i, set())
    return len(gains) - len(mate)


def check(scores, yes):
    """Count individual correct answers at zero and three exact oracle bounds."""
    if (
        not isinstance(scores, np.ndarray)
        or not isinstance(yes, np.ndarray)
        or np.ma.isMaskedArray(scores)
        or np.ma.isMaskedArray(yes)
        or scores.ndim != 2
        or scores.shape[1] != 2
        or not 1 <= len(scores) <= 32
        or scores.dtype != np.float32
        or yes.shape != scores.shape
        or yes.dtype != np.bool_
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 1 to 32 finite FP32 score pairs with binary labels")
    base, gains, losses = _events(scores, yes)
    return {
        "zero": base,
        "constant": base + _unmatched(gains, losses, lambda a, b: True),
        "monotone": base + _unmatched(gains, losses, lambda a, b: a[1] <= b[1]),
        "free": base + _unmatched(gains, losses, lambda a, b: a[0] == b[0]),
    }
