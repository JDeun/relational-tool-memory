"""Independent integer-weight replay of the three possible audit source states."""

import numpy as np


def _route(probability):
    if probability >= 0.7 - 1e-12:
        return 1
    if probability <= 0.3 + 1e-12:
        return 2
    return 0


def replay(audit):
    """Return expected accuracy and five routing choices after each current audit."""
    audit = np.asarray(audit)
    if audit.shape != (32, 32) or audit.dtype != np.bool_:
        raise ValueError("Expected a 32 by 32 boolean audit matrix")
    accuracy = np.empty(audit.shape, dtype=np.float64)
    decisions = np.empty((*audit.shape, 5), dtype=np.int64)
    for stream, observations in enumerate(audit):
        # Each history has the same denominator at a given tick. Python integers
        # preserve its exact relative mass until we ask for the normalized mean.
        high = medium = low = 1
        for t, correct in enumerate(observations):
            high *= 9 if correct else 1
            medium *= 5
            low *= 1 if correct else 9
            total = high + medium + low
            mean = (9 * high + 5 * medium + low) / (10 * total)
            accuracy[stream, t] = mean
            strategy = _route(mean)
            recent = observations[max(0, t - 3) : t + 1]
            decisions[stream, t] = (
                strategy,
                1,
                0,
                int(strategy == 1),
                _route(np.count_nonzero(recent) / recent.size),
            )

            # In units of 1/20, one part from every state plus 17 extra
            # from this state gives 18 parts to stay and one to each other.
            high, medium, low = (17 * w + total for w in (high, medium, low))
    return accuracy, decisions
