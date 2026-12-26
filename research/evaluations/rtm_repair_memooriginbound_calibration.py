"""R8134. Sufficient statistics for shared versus independent calibration."""

import numpy as np

# Joint probabilities of (flag, error) = 00, 01, 10, 11 at orientation zero.
_ZERO = np.array([15, 1, 9, 7], np.float64) / 32


def generate(seed, k, size):
    """Draw independent sources and return only the eight reporters' counts."""
    for number in (k, size):
        if not isinstance(number, (int, np.integer)) or number < 0:
            raise ValueError(
                "Expected nonnegative integer history length and source count"
            )
    rng = np.random.default_rng(seed)
    shared = rng.integers(2, size=size, dtype=np.uint8).astype(bool)
    orientation = rng.integers(2, size=(size, 8), dtype=np.uint8)
    orientation[shared] = orientation[shared, :1]
    counts = np.empty((size, 8, 4), dtype=np.min_scalar_type(int(k)))
    # Sampling by reporter bounds the temporary int64 multinomial array.
    # Orientation one swaps the two flag categories, keeping each error bit.
    for i in range(8):
        draws = rng.multinomial(k, _ZERO, size=size)
        flip = orientation[:, i].astype(bool)
        draws[flip] = draws[flip][:, [2, 3, 0, 1]]
        counts[:, i] = draws
    return counts


def beliefs(counts):
    """Return P(shared), P(orientation 1 | independent), P(orientation 1 | shared).

    All probabilities condition on the counts. The last two columns concern
    the first reporter, who is exchangeable with the other seven.
    """
    counts = np.asarray(counts)
    if (
        counts.ndim != 3
        or counts.shape[1:] != (8, 4)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
    ):
        raise ValueError("Expected nonnegative integer counts of shape (sources,8,4)")
    # The multinomial coefficient cancels. For orientation 1 versus 0 the
    # four likelihood ratios are 3/5, 7, 5/3 and 1/7 respectively.
    c00, c01, c10, c11 = counts.transpose(2, 0, 1)
    odds = np.subtract(c10, c00, dtype=np.float64) * np.log(5 / 3)
    odds += np.subtract(c01, c11, dtype=np.float64) * np.log(7.0)
    pooled = odds.sum(axis=1)
    # Relative to the all-zero likelihood, integrate a single fair
    # orientation after pooling, or integrate eight fair orientations first.
    log_ratio = (
        np.logaddexp(0.0, pooled)
        + 7 * np.log(2.0)
        - np.logaddexp(0.0, odds).sum(axis=1)
    )
    logits = np.column_stack((log_ratio, odds[:, 0], pooled))
    return np.exp(-np.logaddexp(0.0, -logits))
