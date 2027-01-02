"""Exact finite-state filters for three changing Bernoulli tools.

Each row is a separate world. Its belief predicts the next observation.
The only evidence passed to record is the selected tool and its outcome.
"""

from functools import cache
from itertools import permutations, product

import numpy as np


@cache
def _model(mode):
    levels = (0.15, 0.50, 0.85)
    triples = np.array(list(product(levels, repeat=3)))
    if mode == "independent":
        one = 0.97 * np.eye(3) + 0.03 / 3
        transition = np.kron(np.kron(one, one), one)
        rates = triples
        prior = np.full(27, 1 / 27)
    elif mode == "mixture":
        rates = np.vstack((triples, triples, list(permutations(levels))))
        # Environment type persists. Updating the joint distribution also
        # updates its three type masses without normalizing them separately.
        prior = np.repeat([1 / 81, 1 / 81, 1 / 18], [27, 27, 6])
        transition = np.zeros((60, 60))
        # A redraw can yield the previous level. On the diagonal all three
        # choices of arm lead to that same successor with probability 1/3.
        dist = np.count_nonzero(triples[:, None] != triples[None, :], axis=2)
        transition[:27, :27] = 0.94 * np.eye(27) + (0.06 / 9) * np.where(
            dist == 0, 3, dist == 1
        )
        for start, count in ((27, 27), (54, 6)):
            block = slice(start, start + count)
            transition[block, block] = 0.965 * np.eye(count) + 0.035 / count
    else:
        raise ValueError("mode must be 'mixture' or 'independent'")
    for array in (rates, transition, prior):
        array.setflags(write=False)
    return rates, transition, prior


class Filter:
    """Bayes prediction followed by a common discounted exploration bonus."""

    def __init__(self, size, mode):
        if not isinstance(size, (int, np.integer)) or size <= 0:
            raise ValueError("size must be a positive integer")
        self._rates, self._transition, prior = _model(mode)
        self._belief = np.tile(prior, (size, 1))
        self._index = np.arange(size)
        self._n = np.zeros((size, 3))
        self._age = np.zeros((size, 3), dtype=np.int64)

    def mean(self):
        # Guard exact symmetries against last-bit differences in dot products.
        # This readout never feeds back into the Bayesian update.
        return np.round(self._belief @ self._rates, 14)

    def choose(self):
        bonus = 0.27 / np.sqrt(1 + self._n) + 0.12 * np.minimum(self._age / 18, 1)
        return np.argmax(self.mean() + bonus, axis=1)

    def record(self, actions, outcomes):
        actions = np.asarray(actions)
        outcomes = np.asarray(outcomes)
        if (
            actions.shape != self._index.shape
            or outcomes.shape != self._index.shape
            or actions.dtype.kind not in "iu"
            or np.any((actions < 0) | (actions > 2))
            or np.any((outcomes != 0) & (outcomes != 1))
        ):
            raise ValueError(
                "expected one arm in 0..2 and one binary outcome per world"
            )
        p = self._rates.T[actions]
        posterior = self._belief * np.where(outcomes[:, None], p, 1 - p)
        posterior /= posterior.sum(axis=1, keepdims=True)
        self._belief = posterior @ self._transition
        self._n *= 0.975
        self._n[self._index, actions] += 1
        self._age += 1
        self._age[self._index, actions] = 0
