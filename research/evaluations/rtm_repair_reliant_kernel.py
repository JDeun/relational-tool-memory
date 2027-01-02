"""R7108. Label-free similarities in the four frozen string representations."""

from math import fsum

import numpy as np
from rtm_repair_tagbank_direct import _features


def _dot(left, right):
    if len(left) > len(right):
        left, right = right, left
    return fsum(value * right.get(key, 0.0) for key, value in left.items())


def kernel(history, example, route):
    """Return support Gram matrices and query-to-support inner products.

    Each group-language block has four consecutive observations. Their positions
    are retained for the caller, without assigning either response polarity.
    """
    history, example, route = map(np.asarray, (history, example, route))
    if (
        history.shape != (64, 2)
        or example.shape != (128, 2)
        or route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or (route < 0).any()
        or (route >= [8, 2]).any()
    ):
        raise ValueError("Expected 64 observations and 128 group-language routed pairs")
    if any(not isinstance(s, str) for pairs in (history, example) for s in pairs.flat):
        raise ValueError("Expected literal string pairs")

    support = [_features(x, y) for x, y in history]
    gram = np.empty((16, 4, 4, 4), dtype=np.float64)
    for slot in range(16):
        block = support[4 * slot : 4 * slot + 4]
        for channel, features in enumerate(zip(*block, strict=True)):
            matrix = gram[slot, channel]
            for i, left in enumerate(features):
                for j in range(i + 1):
                    matrix[i, j] = matrix[j, i] = _dot(left, features[j])

    cross = np.empty((128, 4, 4), dtype=np.float64)
    for ticket, ((x, y), (group, language)) in enumerate(
        zip(example, route, strict=True)
    ):
        start = 4 * (2 * int(group) + int(language))
        query = _features(x, y)
        for row, observation in enumerate(support[start : start + 4]):
            cross[ticket, :, row] = [
                _dot(left, right)
                for left, right in zip(query, observation, strict=True)
            ]
    return gram, cross
