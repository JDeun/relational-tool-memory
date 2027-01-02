"""Independent check of the response stages selected by per-record confidence."""

import numpy as np

_PATH = (17, 4, 2, 2, 2, 16)
_EPS = 1e-12


def route(prob, state):
    """Return two sign probabilities, the reader choice, and six physical stages."""
    prob, state = np.asarray(prob), np.asarray(state)
    if (
        state.shape != _PATH
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Expected one committed orientation per path and slot")
    if (
        prob.shape != (*_PATH, 4)
        or prob.dtype.kind != "f"
        or not ((prob >= 0) & (prob <= 1)).all()
        or (abs(prob.sum(-1, dtype=float) - 1) > _EPS).any()
    ):
        raise ValueError("Expected four posterior probabilities per path and slot")

    # Absolute orientation order is ++, --, -+, +-. Sum both compatible
    # states for each sign, including when the committed pair has zero mass.
    pp, mm, mp, pm = np.moveaxis(prob.astype(float, copy=False), -1, 0)
    first_plus = (state == 0) | (state == 3)
    second_plus = (state == 0) | (state == 2)
    first = np.where(first_plus, pp + pm, mm + mp)
    second = np.where(second_plus, pp + mp, mm + pm)
    confidence = np.stack([first, second], -1)

    use = np.ones(_PATH, dtype=np.int8)
    use[(second < 0.75 - _EPS) & (first - second >= 0.15 - _EPS)] = 2
    use[(first < 0.75 - _EPS) & (second - first >= 0.15 - _EPS)] = 3
    use[(first < 0.6 - _EPS) & (second < 0.6 - _EPS)] = 0

    stages = np.zeros((*_PATH, 6), dtype=np.int8)
    stages[..., 2] = 1 + state
    stages[..., 3] = 5 + state
    both = use == 1
    for column in (0, 4, 5):
        stages[..., column][both] = stages[..., 3][both]
    keep_first = np.where(first_plus, 9, 10)
    keep_second = np.where(second_plus, 11, 12)
    for code, own, swapped in (
        (2, keep_first, keep_second),
        (3, keep_second, keep_first),
    ):
        mask = use == code
        stages[..., 0][mask] = own[mask]
        stages[..., 4][mask] = swapped[mask]
    return confidence, use, stages
