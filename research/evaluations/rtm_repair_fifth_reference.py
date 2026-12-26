"""Independent four-request inspection references using conditional losses."""

from itertools import product
from math import fsum, prod
from numbers import Integral

import numpy as np


def _inputs(priority, probability, loss):
    priority, probability, loss = (
        np.asarray(x, dtype=np.float64) for x in (priority, probability, loss)
    )
    if (
        priority.ndim != 1
        or not priority.size
        or priority.shape != probability.shape
        or priority.shape != loss.shape
    ):
        raise ValueError("expected aligned nonempty vectors")
    if not all(np.isfinite(x).all() for x in (priority, probability, loss)):
        raise ValueError("nonfinite values")
    if np.any((loss < 0) | (loss > 1)):
        raise ValueError("loss outside [0, 1]")
    total = probability.sum()
    if np.any(probability < 0) or not np.isclose(total, 1, rtol=0, atol=1e-12):
        raise ValueError("invalid probability distribution")
    return priority, probability / total, loss


def draw(priority, probability, loss, count, seed):
    """Return the mean and sample SE across independent groups of four."""
    priority, probability, loss = _inputs(priority, probability, loss)
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 2:
        raise ValueError("at least two independent groups are needed for the SE")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    rng = np.random.default_rng(int(seed))
    success = np.empty(int(count), dtype=np.float64)
    for start in range(0, len(success), 65536):
        block = success[start : start + 65536]
        ids = rng.choice(len(priority), size=(len(block), 4), p=probability)
        # The iid ordering is uniform conditional on the multiset of four
        # observations, so its first maximum is uniform among tied positions.
        chosen = priority[ids].argmax(axis=1)
        remaining = loss[ids]
        remaining[np.arange(len(block)), chosen] = 0
        block[:] = 1 - remaining.sum(axis=1) / 4
    return float(success.mean()), float(success.std(ddof=1) / np.sqrt(len(success)))


def tiny(priority, probability, loss):
    """Exact expectation for small supports by enumerating all ordered quadruples."""
    priority, probability, loss = _inputs(priority, probability, loss)

    def contribution(group):
        weight = prod(probability[i] for i in group)
        top = max(priority[i] for i in group)
        tied = [i for i in group if priority[i] == top]
        saved = fsum(loss[i] for i in tied) / len(tied)
        return weight * (1 - (fsum(loss[i] for i in group) - saved) / 4)

    return fsum(
        contribution(group) for group in product(range(len(priority)), repeat=4)
    )
