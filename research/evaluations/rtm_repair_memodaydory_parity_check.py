"""Adapt the two existing exact Dory score decompositions to FP32 arrays."""

import numpy as np
from rtm_repair_memodaydory_parity import decompose
from rtm_repair_memodaydory_paritycheck import audit


def counts(base, plus, minus, yes):
    """Return bool votes[16,N,2] and int64 fixes and losses [4,N,2] for FP32 score pairs.

    Mask bits from low to high select the odd mean, odd residual, even
    mean and even residual. Credits sum changes in correctness over all
    24 orderings, with no averaging or threshold tolerance.
    """
    if (
        not isinstance(yes, np.ndarray)
        or np.ma.isMaskedArray(yes)
        or yes.dtype != np.bool_
        or yes.ndim != 2
        or yes.shape[1] != 2
        or not len(yes)
    ):
        raise ValueError("Expected a nonempty boolean array [N, 2]")
    for scores in (base, plus, minus):
        if (
            not isinstance(scores, np.ndarray)
            or np.ma.isMaskedArray(scores)
            or scores.shape != yes.shape
            or scores.dtype != np.float32
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Expected finite matching FP32 arrays [N, 2]")

    votes = np.empty((16, *yes.shape), dtype=np.bool_)
    fixed = np.empty((4, *yes.shape), dtype=np.int64)
    lost = np.empty_like(fixed)
    for i in range(len(yes)):
        b, p, n, y = (tuple(x[i].tolist()) for x in (base, plus, minus, yes))
        # Set both reference terms to the unedited path. The older 20-arm
        # trial used a second readout as the reference for the odd residual.
        raw = decompose(b, p, n, b, y)
        if raw != audit(b, p, n, b, y):
            raise ArithmeticError("Integer and rational attribution disagree")
        votes[:, i] = raw["masks"]
        fixed[:, i] = raw["fixed"]
        lost[:, i] = raw["lost"]
    return votes, fixed, lost


def check(base, plus, minus, yes):
    votes, fixed, lost = counts(base, plus, minus, yes)
    return votes, fixed - lost
