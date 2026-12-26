"""Exact paired comparison with one sign per eight-row scenario."""

from collections import defaultdict

import numpy as np


def compare(net):
    """Summarize candidate-minus-reference counts and a two-sided sign test.

    Conditional on the scenario magnitudes, this permutation test assumes
    the two methods are exchangeable independently within each scenario.
    Each sign swaps all eight rows together. Accuracy rates alone cannot
    establish that assumption or recover the paired counts.
    """
    if (
        not isinstance(net, np.ndarray)
        or np.ma.isMaskedArray(net)
        or net.ndim != 1
        or net.dtype.kind != "i"
        or not 1 <= net.size <= 24
        or (net < -8).any()
        or (net > 8).any()
    ):
        raise ValueError("Expected 1 to 24 signed integer scenario counts in [-8, 8]")

    values = net.tolist()
    total = sum(values)
    ways = {0: 1}
    for value in values:
        updated = defaultdict(int)
        for subtotal, count in ways.items():
            # For zero both signs reach the same sum and must both count.
            updated[subtotal + value] += count
            updated[subtotal - value] += count
        ways = updated
    return {
        "net": total,
        "wins": sum(x > 0 for x in values),
        "ties": values.count(0),
        "losses": sum(x < 0 for x in values),
        "leaveOne": [total - max(values), total - min(values)],
        "numerator": sum(n for s, n in ways.items() if abs(s) >= abs(total)),
        "denominator": 1 << len(values),
    }
