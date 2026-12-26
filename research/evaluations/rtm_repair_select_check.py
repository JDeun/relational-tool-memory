"""Independent R6110–6119 audit of selected readers and both inspection budgets."""

import numpy as np


def _cost(exact, inspected, far):
    # Every arm has the same denominator within a subset. Compare integer fifths.
    units = 5 * (~exact) + inspected
    return np.stack([units.sum(axis=(-2, -1)), units[..., far].sum(axis=-1)], axis=-1)


def verify(prob, buy, exact, matched, target, far, mode):
    """Check observed repairs and return model-specific adoption and uniqueness."""
    prob, buy, exact, matched, target, far, mode = map(
        np.asarray, (prob, buy, exact, matched, target, far, mode)
    )
    shape = (2, 13, 12, 4)
    if prob.shape != shape or prob.dtype.kind != "f":
        raise ValueError("expected floating field probabilities")
    prob = prob.astype(np.float64, copy=False)
    if not np.all((prob >= 0) & (prob <= 1)):
        raise ValueError("invalid field probability")
    for mask in (buy, exact, matched):
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError("invalid inspection or outcome table")
    for label in (target, far):
        if label.shape != (12, 4) or label.dtype != np.bool_:
            raise ValueError("invalid label table")
    for field in (True, False):
        for other in (True, False):
            if not np.all(((target == field) & (far == other)).sum(axis=-1) == 1):
                raise ValueError("unbalanced field and error types")
    if (
        mode.shape != (2, 12, 4)
        or mode.dtype.kind not in "iu"
        or not np.isin(mode, [0, 1, 2]).all()
    ):
        raise ValueError("invalid memory mode")

    # Validate the routing implied by mode. Raw evidence is not part of this API.
    for arm, episode, joint in (
        (8, 1, 0),
        (9, 4, 4),
        (10, 4, 5),
        (11, 4, 6),
        (12, 4, 7),
    ):
        source = np.where(
            mode == 0, prob[:, 3], np.where(mode == 1, prob[:, episode], prob[:, joint])
        )
        if not np.array_equal(prob[:, arm], source):
            raise ValueError(f"wrong forecast selected for arm {arm}")

    location = np.abs(prob - 0.5).argmin(axis=-1)
    if not np.array_equal(buy, location[..., None] == np.arange(4)):
        raise ValueError("wrong inspection or tie break")
    predicted = (prob >= 0.5) == target
    baseline = buy[:, 3:4]
    if not np.array_equal(exact, predicted | buy):
        raise ValueError("invalid own inspection outcomes")
    if not np.array_equal(matched, predicted | baseline):
        raise ValueError("invalid matched inspection outcomes")

    own = _cost(exact, buy, far)
    fixed = _cost(matched, baseline, far)
    brier = np.square(prob - target).mean(axis=-1)
    delta = brier - brier[:, 8:9]
    mean = delta.mean(axis=-1)
    se = delta.std(axis=-1, ddof=1) / np.sqrt(12)
    better = (mean >= 0.01) & (mean > 2 * se)
    affordable = (own[:, 8:9] <= own).all(axis=-1)
    matched_safe = (fixed[:, 8:9] <= fixed).all(axis=-1)
    passed = (
        (mode == 2).any(axis=(1, 2))
        & better[:, 3]
        & affordable[:, 3]
        & affordable[:, 0]
        & (own[:, 8] < own[:, 0]).any(axis=-1)
    )
    controls = np.arange(13) != 8
    unique = passed & (better & affordable & matched_safe)[:, controls].all(axis=-1)
    return {"passed": passed, "unique": unique}
