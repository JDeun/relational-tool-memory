"""Reachable signs under a mean-preserving nonnegative contrast scale."""

import numpy as np


def possible(base):
    """Return a boolean row per pair in pattern order 00, 01, 10, 11."""
    if (
        type(base) is not np.ndarray
        or base.ndim != 2
        or base.shape[1] != 2
        or not len(base)
        or base.dtype != np.float32
        or not np.isfinite(base).all()
    ):
        raise ValueError("Expected nonempty pairs of finite FP32 scores")
    a, b = base.T
    # Scale zero realizes the only equal-sign pattern allowed by the sum.
    # Comparing a with -b avoids rounding either the sum or its half.
    positive_mean = a > -b
    # Scaling cannot reverse the order. For distinct scores a sufficiently
    # large finite scale makes just the larger one strictly positive.
    return np.column_stack((~positive_mean, a < b, a > b, positive_mean))
