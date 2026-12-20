"""Independent R6185–92 block costs for four policies sharing a paid prefix."""

import numpy as np


def _agreements(initial, joint):
    # Prefix counts are common to all policies. A flipped verifier reports
    # the other field, regardless of the orientation of the original report.
    p = 0.0
    for fault in (0, 1):
        for flip in (0, 1):
            p += joint[initial == (fault ^ flip), fault, flip].sum()
    p = np.clip(p, 0.0, 1.0)
    counts = np.zeros(13)
    counts[0] = 1.0
    for _ in range(12):
        previous = counts.copy()
        counts *= 1 - p
        counts[1:] += previous[:-1] * p
    return counts


def _score(initial, joint, plans):
    counts = _agreements(initial, joint)
    # Marginalize over the independent prefix before scoring each suffix row.
    second, first, inspect = (
        np.einsum("ank,k->an", plans == action, counts) for action in range(3)
    )
    row_mass = joint.sum(axis=(1, 2))
    verifier_error = joint[:, :, 1].sum(axis=1)
    suffix_error = (
        second @ joint[:, 1, :].sum(axis=1)
        + first @ joint[:, 0, :].sum(axis=1)
        + inspect @ verifier_error
    )
    error = (12 * verifier_error.sum() + 52 * suffix_error) / 64
    buy = (12 + 52 * (inspect @ row_mass)) / 64
    return np.stack((error, buy, error + 0.04 * buy), axis=-1)


def verify(initial, weight, plans, values):
    """Check normal and reversed costs and return the maximum absolute error."""
    initial = np.asarray(initial)
    plans = np.asarray(plans)
    weight = np.asarray(weight, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n = initial.size
    if (
        not n
        or initial.shape != (n,)
        or initial.dtype.kind != "b"
        or weight.shape != (n, 2, 2)
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or abs(weight.sum() - 1) > 1e-12
        or plans.shape != (4, n, 13)
        or plans.dtype != np.uint8
        or (plans > 2).any()
        or values.shape != (2, 4, 3)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid initial choices, joint mass, suffix plans or metrics")
    expected = np.stack(
        [
            _score(initial, orientation, plans)
            for orientation in (weight, weight[:, ::-1, :])
        ]
    )
    discrepancy = float(np.max(np.abs(values - expected)))
    if discrepancy > 1e-11:
        raise ValueError(
            f"Inconsistent whole-block metrics, maximum error {discrepancy}"
        )
    return discrepancy
