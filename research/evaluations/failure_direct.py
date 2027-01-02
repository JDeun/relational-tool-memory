"""External Bayesian baseline for causal diagnostics.

Condition on the observed attributes. Segment boundaries, relation and confidence
are latent. A change permits a fresh relation, with independent parameters on
either side. The likelihood is for ordered observations, with no multinomial
factor. The diagnostic channel is stationary given the cause, so its likelihood
for the history cancels in every posterior ratio. Its joint errors need not be
independent. No holdout observations are used in fitting that channel.
"""

from itertools import combinations

import numpy as np

_PAIRS = np.array(list(combinations(range(4), 2)))
_STRENGTH = np.array([0.25, 1.0, 4.0, 16.0])
_LENGTH = 24
_RECENT = range(4, 13)


def _check(data, width, rank):
    a = np.asarray(data)
    if (
        a.ndim != rank
        or a.shape[-1] != width
        or (rank == 3 and a.shape[1] != _LENGTH)
        or not np.issubdtype(a.dtype, np.integer)
    ):
        raise ValueError("Invalid history or context dimensions or type")
    if np.any(a < 0) or np.any(a > np.array([1, 1, 1, 1, 2, 1, 1][:width])):
        raise ValueError("Invalid context, cause or diagnostic code")
    return a.astype(np.intp, copy=False)


def _cells(attributes):
    """Six parity partitions and six four-cell partitions."""
    i = attributes[..., _PAIRS[:, 0]]
    j = attributes[..., _PAIRS[:, 1]]
    return np.concatenate((i ^ j, 2 * i + j), axis=-1)


def _log_rising(a):
    """Lookup of log(a * ... * (a+n-1)) for every possible count n."""
    increments = np.log(a + np.arange(_LENGTH)[:, None])
    return np.vstack((np.zeros_like(a), np.cumsum(increments, axis=0)))


class Direct:
    """Average the 12 partitions and four prior concentrations per segment.

    No change has prior mass 1/2, with the rest split uniformly among changes
    leaving a final segment of length 4 through 12. The training population
    supplies an empirical prior mean and the four diagnostic outcomes per cause.
    """

    def __init__(self, train):
        a = _check(train, 7, 3)
        if not len(a):
            raise ValueError("Empty training population")
        code = (4 * a[..., 4] + 2 * a[..., 5] + a[..., 6]).ravel()
        counts = np.bincount(code, minlength=12).reshape(3, 2, 2)
        causes = counts.sum((1, 2)) + 0.5
        self.emission = (counts + 0.5) / (counts.sum((1, 2), keepdims=True) + 2.0)
        self._alpha = _STRENGTH[:, None] * (causes / causes.sum())
        self._num = tuple(_log_rising(a) for a in self._alpha.T)
        self._den = _log_rising(_STRENGTH)

    def _segment(self, counts, target=None):
        # counts[batch, partition, cell, cause]. Last logp axis is strength.
        logp = -self._den[counts.sum(-1)]
        for cause, table in enumerate(self._num):
            logp += table[counts[..., cause]]
        logp = logp.sum(axis=2)
        peak = logp.max(axis=(1, 2), keepdims=True)
        weights = np.exp(logp - peak)
        mass = weights.sum(axis=(1, 2))
        evidence = peak[:, 0, 0] + np.log(mass / (logp.shape[1] * logp.shape[2]))
        if target is None:
            return evidence
        b, k = target.shape
        at_query = counts[np.arange(b)[:, None], np.arange(k), target]
        predictive = at_query[:, :, None, :] + self._alpha
        predictive /= predictive.sum(axis=-1, keepdims=True)
        return evidence, np.einsum("bkc,bkcd->bd", weights, predictive) / mass[:, None]

    def predict(self, past, query):
        """Predict P(cause,X,Y | 24 past verified rows, current attributes)."""
        a = _check(past, 7, 3)
        q = _check(query, 4, 2)
        if len(q) != len(a):
            raise ValueError("Different batch sizes")
        target = _cells(q)
        events = 3 * _cells(a[..., :4]) + a[..., 4, None]
        # Prefix counts for each context partition. All counts fit in uint8.
        prefix = np.eye(12, dtype=np.uint8)[events].cumsum(axis=1, dtype=np.uint8)
        prefix = prefix.reshape(len(a), _LENGTH, target.shape[1], 4, 3)
        total = prefix[:, -1]
        ll, prob = self._segment(total, target)
        scores, forecasts = [ll], [prob]
        for recent in _RECENT:
            early = prefix[:, -recent - 1]
            late_ll, late_prob = self._segment(total - early, target)
            # The common factor 1/2 drops out under normalization.
            scores.append(self._segment(early) + late_ll - np.log(len(_RECENT)))
            forecasts.append(late_prob)
        scores = np.stack(scores)
        w = np.exp(scores - scores.max(axis=0))
        w /= w.sum(axis=0)
        causes = np.einsum("tb,tbc->bc", w, np.stack(forecasts))
        return causes[:, :, None, None] * self.emission
