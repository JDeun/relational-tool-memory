"""R6124–6131 independent checks for grouped relation projections."""

import numpy as np


def _affordable(success, inspected, far):
    # Integer fifths of one failed repair. The denominators are fixed by subset.
    units = 5 * (~success) + inspected
    total = units.sum(axis=(-2, -1))
    other = units[..., far].sum(axis=-1)
    return (total[:, 8:9] <= total) & (other[:, 8:9] <= other)


def verify(prob, buy, exact, matched, target, far):
    """Reconstruct both inspection outcomes and test the three separate gates."""
    prob, buy, exact, matched, target, far = map(
        np.asarray, (prob, buy, exact, matched, target, far)
    )
    shape = (2, 15, 36, 4)
    if prob.shape != shape or prob.dtype.kind != "f":
        raise ValueError("invalid probability table")
    prob = prob.astype(np.float64, copy=False)
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("invalid field probability")
    for result in (buy, exact, matched):
        if result.shape != shape or result.dtype != np.bool_:
            raise ValueError("invalid inspection or repair table")
    for label in (target, far):
        if label.shape != (36, 4) or label.dtype != np.bool_:
            raise ValueError("invalid repair labels")
    for field in (True, False):
        for distance in (True, False):
            if not np.all(((target == field) & (far == distance)).sum(axis=-1) == 1):
                raise ValueError("unbalanced field and error types")

    selected = np.abs(prob - 0.5).argmin(axis=-1)
    if not np.array_equal(buy, selected[..., None] == np.arange(4)):
        raise ValueError("wrong inspection or tie break")
    correct = (prob >= 0.5) == target
    fixed = buy[:, 3:4]
    if not np.array_equal(exact, correct | buy):
        raise ValueError("own inspection outcomes disagree")
    if not np.array_equal(matched, correct | fixed):
        raise ValueError("matched inspection outcomes disagree")

    error = np.square(prob - target).mean(axis=-1)
    saved = error - error[:, 8:9]
    gain = saved.mean(axis=-1)
    precise = gain > 2 * saved.std(axis=-1, ddof=1) / np.sqrt(saved.shape[-1])
    own = _affordable(exact, buy, far)
    shared = _affordable(matched, fixed, far)
    better = (gain >= 0.01) & precise & own
    specific = (gain >= 0.005) & precise
    controls = [*range(8), 9, 10, 13, 14]
    return {
        "improved": better[:, [0, 3]].all(axis=-1),
        "specific": specific[:, [11, 12]].all(axis=-1),
        "unique": (better & shared)[:, controls].all(axis=-1),
    }
