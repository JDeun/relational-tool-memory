"""R9019. Track a daily reliability prior and use it for local source inference."""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

import numpy as np
from rtm_repair_memodayprobevalue_direct import _joint

_TENTHS = (9, 7, 5)


@lru_cache(maxsize=3)
def _distribution(r):
    # Given a mask, unanimity occurs for either +++ or --- relative to the
    # first receipt. Reversing the group's preference just swaps these events.
    single = defaultdict(int)
    for mask in product((0, 1), repeat=3):
        e = sum(mask)
        unanimous = r ** (3 - e) * (10 - r) ** e + r**e * (10 - r) ** (3 - e)
        single[e, 1] += unanimous
        single[e, 0] += 1000 - unanimous
    # Keep exact integer mass over (errors used, unanimous groups).
    mass = {(0, 0): 1}
    for _ in range(8):
        nxt = defaultdict(int)
        for (used, k), weight in mass.items():
            for (errors, unanimous), ways in single.items():
                if used + errors <= 6:
                    nxt[used + errors, k + unanimous] += weight * ways
        mass = nxt
    total = comb(24, 6) * 1000**8
    return tuple(mass[6, k] / total for k in range(9))


def likelihood():
    """P(K=k | rate) for rates .9, .7, .5 and k from zero to eight."""
    return np.array([_distribution(r) for r in _TENTHS], dtype=np.float64)


def filter_prior(counts):
    """Predict each day's rate distribution before observing that day's K."""
    counts = np.asarray(counts)
    if (
        counts.ndim == 0
        or counts.dtype.kind not in "iu"
        or np.any((counts < 0) | (counts > 8))
    ):
        raise ValueError("Expected an integer day axis of counts in [0, 8]")
    table = likelihood().T
    prior = np.full((*counts.shape[:-1], 3), 1 / 3)
    out = np.empty((*counts.shape, 3), dtype=np.float64)
    for day in range(counts.shape[-1]):
        out[..., day, :] = prior
        updated = prior * table[counts[..., day]]
        # .94 on the diagonal and .03 on each of the other entries.
        prior = 0.03 + 0.91 * (updated / updated.sum(axis=-1, keepdims=True))
    return out


@lru_cache(maxsize=1)
def _table():
    # Columns are evidence mass, then mass agreeing with the first receipt
    # at each probed policy and at any one of the five untouched policies.
    return np.array(
        [
            [_joint(reply, (Fraction(r, 10),))[:5] for r in _TENTHS]
            for reply in product((0, 1), repeat=3)
        ],
        dtype=np.float64,
    )


def posterior(h, a, y, prior):
    """Return P(B) from a day prior and just the group's three local replies."""
    h, a, y = map(np.asarray, (h, a, y))
    prior = np.asarray(prior, dtype=np.float64)
    if (
        h.shape[-2:] != (8, 8)
        or a.shape[-2:] != (8, 3)
        or y.shape[-2:] != (8, 3)
        or prior.shape[-1:] != (3,)
    ):
        raise ValueError("Expected eight groups with three probes and a daily prior")
    if not np.all((h == -1) | (h == 1)) or not np.all((y == -1) | (y == 1)):
        raise ValueError("Expected signed votes")
    if (
        a.dtype.kind not in "iu"
        or np.any((a < 0) | (a > 7))
        or np.any(np.diff(np.sort(a, axis=-1), axis=-1) == 0)
    ):
        raise ValueError("Expected three distinct local indices in [0, 7]")
    if np.any(prior < 0) or not np.allclose(prior.sum(-1), 1, rtol=0, atol=1e-12):
        raise ValueError("Expected normalized nonnegative daily probabilities")
    batch = np.broadcast_shapes(
        h.shape[:-2], a.shape[:-2], y.shape[:-2], prior.shape[:-1]
    )
    h = np.broadcast_to(h, (*batch, 8, 8))
    a = np.broadcast_to(a, (*batch, 8, 3))
    agreement = np.take_along_axis(h, a, axis=-1) == y
    code = agreement @ np.array([4, 2, 1])
    # Mix joint masses before normalization, so each observed pattern
    # reweights the reliability hypotheses in this group alone.
    mass = np.einsum("...r,...grc->...gc", prior, _table()[code])
    same = mass[..., 1:] / mass[..., :1]
    p = np.broadcast_to(same[..., -1:], h.shape).copy()
    np.put_along_axis(p, a, same[..., :3], axis=-1)
    return np.where(h > 0, p, 1 - p)
