"""Exact filtering and supervised mixture EM for six binary delivery links.

Each log entry marks the states whose noiseless answer agrees with that entry.
The observation error flips a binary answer, independently given its episode
class. The hidden transition either preserves the state or toggles one link.
"""

import numpy as np

_BITS = 1 << np.arange(6)
_STATES = np.arange(64)


def _errors(old, recent):
    old, recent = np.asarray(old), np.asarray(recent)
    if old.ndim != 3 or old.shape[1:] != (12, 64):
        raise ValueError("Expected old compatibility of shape [batch,12,64]")
    if recent.shape != (len(old), 4, 64):
        raise ValueError("Expected recent compatibility of shape [batch,4,64]")
    if not len(old):
        raise ValueError("Empty batch")
    for x in (old, recent):
        if not np.all((x == 0) | (x == 1)):
            raise ValueError("Compatibility must be binary")
    return 12 - old.sum(1, dtype=np.intp), 4 - recent.sum(1, dtype=np.intp)


def _likelihood(count, rate):
    # Probability of this ordered record, with no binomial multiplicity.
    errors = np.arange(count + 1)
    return rate**errors * (1 - rate) ** (count - errors)


def posterior(old, recent, params):
    """Return current-state probabilities [batch,64] using fitted class priors."""
    earlier, now = _errors(old, recent)
    params = np.asarray(params, dtype=np.float64)
    if (
        params.shape not in ((1, 3), (2, 3))
        or not np.all((params >= 0) & (params <= 1))
        or abs(params[:, 0].sum() - 1) > 1e-10
    ):
        raise ValueError("Expected normalized [class weight, error, change] rows")
    active = np.any(earlier != earlier[:, :1], axis=1)
    joint = np.zeros_like(now, dtype=np.float64)
    for weight, rate, change in params:
        if weight == 0:
            continue
        prior = _likelihood(12, rate)[earlier]
        # Constant rows are invariant under every one-link toggle. Their
        # likelihood still counts as evidence when the classes are mixed.
        if change and active.any():
            part = prior[active]
            neighbors = np.zeros_like(part)
            for bit in _BITS:
                neighbors += part[:, _STATES ^ bit]
            prior[active] = (1 - change) * part + (change / 6) * neighbors
        joint += weight * prior * _likelihood(4, rate)[now]
    # Only the common uniform old-state factor 1/64 was dropped.
    mass = joint.sum(1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("Zero probability for the observed history")
    return joint / mass


def fit(old, recent, truth, mixed=True):
    """Estimate [weight, error, change] with 24 supervised EM iterations.

    Only the current state is labelled. Each update sums over the class and
    the seven possible previous states. Beta(2,2) MAP updates add one count
    to each side of every Bernoulli estimate.
    """
    earlier, now = _errors(old, recent)
    truth = np.asarray(truth)
    if (
        truth.shape != (len(now),)
        or truth.dtype.kind not in "iu"
        or np.any(truth < 0)
        or np.any(truth >= 64)
    ):
        raise ValueError("Expected one current state ID in [0,63] per episode")
    batch = np.arange(len(truth))
    previous = truth.astype(np.intp)[:, None] ^ np.r_[0, _BITS]
    misses = earlier[batch[:, None], previous] + now[batch, truth, None]
    params = np.array(
        [[0.5, 0.04, 0.25], [0.5, 0.28, 0.75]] if mixed else [[1.0, 0.16, 0.5]]
    )
    responsibilities = np.empty((len(truth), len(params), 7))
    for _ in range(24):
        for k, (weight, rate, change) in enumerate(params):
            trans = np.full(7, change / 6)
            trans[0] = 1 - change
            responsibilities[:, k] = weight * trans * _likelihood(16, rate)[misses]
        responsibilities /= responsibilities.sum((1, 2), keepdims=True)
        totals = responsibilities.sum((0, 2))
        params[:, 0] = (totals + 1) / (len(truth) + len(params))
        failures = np.einsum("bkh,bh->k", responsibilities, misses)
        params[:, 1] = (failures + 1) / (16 * totals + 2)
        params[:, 2] = (responsibilities[:, :, 1:].sum((0, 2)) + 1) / (totals + 2)
    return params
