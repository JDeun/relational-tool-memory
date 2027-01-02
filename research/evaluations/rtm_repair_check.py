"""Independent R6087 verification of inspection, repair, and paired comparisons."""

import numpy as np


def _cost(exact, buy, select):
    # Integer fifths keep identical costs equal even for different purchase counts.
    errors = np.count_nonzero(~exact[..., select], axis=-1)
    checks = np.count_nonzero(buy[..., select], axis=-1)
    return (5 * errors + checks) / (5 * np.count_nonzero(select))


def verify(prob, buy, exact, target, far):
    """Check the logged decisions and evaluate the two gates for each backbone."""
    prob, buy, exact, target, far = map(np.asarray, (prob, buy, exact, target, far))
    shape = (2, 8, 12, 4)
    if prob.shape != shape or prob.dtype.kind != "f":
        raise ValueError("expected floating field probabilities")
    prob = prob.astype(np.float64, copy=False)
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    for mask in (buy, exact, target, far):
        if mask.dtype != np.bool_:
            raise ValueError("expected boolean decision and label tables")
    if (
        buy.shape != shape
        or exact.shape != shape
        or target.shape != shape[-2:]
        or far.shape != target.shape
    ):
        raise ValueError("invalid decision or label shape")
    for field in (True, False):
        for distance in (True, False):
            count = ((target == field) & (far == distance)).sum(axis=-1)
            if np.any(count != 1):
                raise ValueError(
                    "each pair must contain all four field and distance combinations"
                )

    # np.argmin returns the earliest case for ties in the shuffled order.
    first = np.abs(prob - 0.5).argmin(axis=-1)
    if not np.array_equal(buy, first[..., None] == np.arange(4)):
        raise ValueError("invalid inspection choice")
    if not np.array_equal(exact, buy | ((prob >= 0.5) == target)):
        raise ValueError("repair outcomes do not match inspected or predicted fields")

    brier = np.square(prob - target).mean(axis=-1)
    saving = brier[:, 1:] - brier[:, :1]
    mean = saving.mean(axis=-1)
    se = saving.std(axis=-1, ddof=1) / np.sqrt(12)
    passes = (mean >= 0.01) & (mean > 2 * se)
    for select in (np.ones_like(far), far):
        cost = _cost(exact, buy, select)
        passes &= cost[:, :1] <= cost[:, 1:]
    return {"improved": passes[:, 2], "unique": passes.all(axis=1)}
