"""Exact two-sided sign-flip test on independent, paired hit differences."""

import numpy as np


def _tail(ones, twos, budget):
    """Count sign patterns with total magnitude of negative terms <= budget."""
    # Visit k negative twos in descending order. The compatible prefix of
    # binomial coefficients for negative ones then only grows.
    result = prefix = j = 0
    ways_one = ways_two = 1
    for k in range(twos, -1, -1):
        limit = min(ones, budget - 2 * k)
        while j <= limit:
            prefix += ways_one
            ways_one = ways_one * (ones - j) // (j + 1)
            j += 1
        result += ways_two * prefix
        ways_two = ways_two * k // (twos - k + 1)
    return result


def exact(delta):
    """Return the signed histogram, leave-one-pair-out minimum and null tail.

    The histogram uses bins -2 through +2. Each nonzero pair contributes one
    independent fair sign conditional on its magnitude. The exact fraction
    uses decimal strings and keeps the full power-of-two denominator.
    """
    if (
        type(delta) is not np.ndarray
        or delta.ndim != 1
        or not delta.size
        or delta.dtype.kind not in "iu"
        or int(delta.min()) < -2
        or int(delta.max()) > 2
    ):
        raise ValueError("Expected a nonempty integer vector of differences in [-2, 2]")
    counts = np.bincount(delta.astype(np.intp) + 2, minlength=5).tolist()
    m2, m1, _, p1, p2 = counts
    observed = 2 * (p2 - m2) + p1 - m1
    ones, twos = m1 + p1, m2 + p2
    denominator = 1 << (ones + twos)
    if observed == 0:
        numerator = denominator
    else:
        # The positive and negative tails are disjoint and equally large.
        budget = (ones + 2 * twos - abs(observed)) // 2
        numerator = 2 * _tail(ones, twos, budget)
    return {
        "counts": counts,
        "observed": observed,
        "low": observed - int(delta.max()),
        "numerator": str(numerator),
        "denominator": str(denominator),
        "p": numerator / denominator,
    }
