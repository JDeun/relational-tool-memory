"""Independent scalar replay of the five paired-source score transformations."""

from itertools import product
from math import log

import numpy as np

FIELDS = (
    "hits",
    "conflictHits",
    "invariantHits",
    "englishHits",
    "koreanHits",
    "corrected",
    "harmed",
    "bothConflict",
    "bothInvariant",
)


def _validate(scores, derived, yes, conflict, english):
    for x, shape, dtype in (
        (scores, (12, 8, 4, 2), np.float32),
        (derived, (5, 12, 8, 4, 2), np.float64),
        (yes, (8, 4, 2), np.bool_),
        (conflict, (8, 4), np.bool_),
        (english, (8, 4), np.bool_),
    ):
        if not isinstance(x, np.ndarray) or x.shape != shape or x.dtype != dtype:
            raise ValueError("Invalid paired-source shape or dtype")
    if not np.isfinite(scores).all() or not np.isfinite(derived).all():
        raise ValueError("Nonfinite paired-source scores")
    if conflict.sum() != 16 or english.sum() != 16:
        raise ValueError("Unbalanced paired-source masks")
    if not np.array_equal(yes[..., 0] != yes[..., 1], conflict):
        raise ValueError("Conflicting source pairs disagree with labels")


def _modes(x, y):
    mean = (x + y) / 2
    delta = (x - y) / 2
    active = abs(x - y) >= log(3)
    original = (x, y)
    contrast = (delta, -delta)
    return (
        original,
        contrast if active else original,
        contrast,
        contrast if active else (mean, mean),
        (-delta, delta) if active else original,
    )


def verify(scores, derived, yes, conflict, english):
    """Check values and decisions before counting pairs and individual answers."""
    _validate(scores, derived, yes, conflict, english)
    counts = {key: np.zeros((5, 12), np.int64) for key in FIELDS}
    for arm, batch, pair in product(range(12), range(8), range(4)):
        original = tuple(map(float, scores[arm, batch, pair]))
        labels = yes[batch, pair]
        changed = conflict[batch, pair]
        by_type = "conflictHits" if changed else "invariantHits"
        by_pair = "bothConflict" if changed else "bothInvariant"
        by_language = "englishHits" if english[batch, pair] else "koreanHits"
        for mode, expected in enumerate(_modes(*original)):
            correct = 0
            for source, value in enumerate(expected):
                actual = float(derived[mode, arm, batch, pair, source])
                if abs(actual - value) > 1e-12 or (actual > 0) != (value > 0):
                    raise ValueError("Derived score or answer failed scalar replay")
                before = (original[source] > 0) == bool(labels[source])
                after = (actual > 0) == bool(labels[source])
                correct += after
                counts["corrected"][mode, arm] += after and not before
                counts["harmed"][mode, arm] += before and not after
            counts["hits"][mode, arm] += correct
            counts[by_type][mode, arm] += correct
            counts[by_language][mode, arm] += correct
            counts[by_pair][mode, arm] += correct == 2
    return {key: matrix.tolist() for key, matrix in counts.items()}
