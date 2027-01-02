"""Minimum sign disagreements under a common offset on enabled pairs."""

import numpy as np


def match(base, target, enable):
    """Count mismatched signs; real offsets are unrestricted, fixed ones use FP32."""
    if (
        not isinstance(base, np.ndarray)
        or base.ndim != 2
        or base.shape[1] != 2
        or base.dtype != np.float32
        or not np.isfinite(base).all()
        or not isinstance(target, np.ndarray)
        or target.shape != base.shape
        or target.dtype != np.bool_
        or not isinstance(enable, np.ndarray)
        or enable.shape != (len(base),)
        or enable.dtype != np.bool_
    ):
        raise ValueError("Expected finite FP32 pairs, boolean targets and a pair mask")

    wrong = (base > 0) != target
    off = int(np.count_nonzero(wrong[~enable]))
    scores, labels = base[enable], target[enable]
    # A mixed pair needs the positive target to have a strictly larger score.
    incompatible = (labels[:, 0] & ~labels[:, 1] & (scores[:, 0] <= scores[:, 1])) | (
        labels[:, 1] & ~labels[:, 0] & (scores[:, 1] <= scores[:, 0])
    )
    order = int(np.count_nonzero(incompatible))

    # Sweep the threshold -b from below all scores. At a tied value every
    # member becomes nonpositive simultaneously, including signed zeros.
    values = scores.ravel()
    permutation = np.argsort(values)
    sorted_values = values[permutation]
    initial = int(np.count_nonzero(~labels))
    minimum = off + initial
    if values.size:
        changes = np.where(labels.ravel()[permutation], 1, -1).cumsum(dtype=np.int64)
        ends = np.r_[sorted_values[:-1] != sorted_values[1:], True]
        minimum += min(0, int(changes[ends].min()))

    def fixed(amount):
        shifted = np.add(scores, np.float32(amount), dtype=np.float32)
        return off + int(np.count_nonzero((shifted > 0) != labels))

    return {
        "minimum": minimum,
        "pairwise": off + order,
        "off": off,
        "order": order,
        "small": fixed(0.4),
        "large": fixed(0.8),
        "unchanged": int(np.count_nonzero(wrong)),
    }
