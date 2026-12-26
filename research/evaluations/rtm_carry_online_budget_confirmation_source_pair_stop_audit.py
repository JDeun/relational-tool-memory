"""R5689. Audit archive stopping by enumerating all 12-bit recent histories."""

from math import comb

import numpy as np

DEPTH = np.arange(9)
HITS = np.arange(13)
VALID = HITS <= 4 + DEPTH[:, None]
OLD_COEFFICIENT = np.array([comb(8, int(i)) for i in DEPTH])
# One row for every ordered realization of the four initial and eight optional
# checks. Columns give the available hit total before each possible decision.
PREFIX = ((np.arange(4096)[:, None] >> np.arange(12)) & 1).cumsum(axis=1)[:, 3:]


def _multiplicity(decisions):
    """Count distinct terminal prefixes for each length and old hit count."""
    result = np.empty(decisions.shape, dtype=np.int64)
    old = DEPTH[:, None]
    path = np.arange(len(PREFIX))
    for index, policy in enumerate(decisions):
        # Evaluate every prospective decision, then take the first stop.
        # No post-stop observation is used to select a prefix.
        keep = policy.transpose(1, 0, 2)[:, DEPTH, PREFIX]
        depth = (~keep).argmax(axis=-1)
        recent = PREFIX[path, depth]
        flat = ((depth * 9 + old) * 13 + recent).ravel()
        result[index] = np.bincount(flat, minlength=policy.size).reshape(policy.shape)
    # Each stopped prefix appeared once for every unused suffix.
    suffix = (1 << (8 - DEPTH))[:, None, None]
    if (result % suffix).any():
        raise ArithmeticError("Terminal prefix depends on an unseen suffix")
    return result // suffix


def flow(decisions, rates):
    """Return [length, regime, rate, depth, old hits, recent hits] stopped mass.

    The old eight trials have accuracy q or 1-q in regimes 0 and 1. All
    recent trials use q. Each (length, regime, rate) distribution sums to one.
    """
    decisions, rates = map(np.asarray, (decisions, rates))
    if (
        decisions.ndim != 4
        or decisions.shape[1:] != (9, 9, 13)
        or not len(decisions)
        or decisions.dtype.kind != "b"
        or decisions[:, -1].any()
        or (decisions & ~VALID[:, None, :]).any()
        or rates.ndim != 1
        or not len(rates)
        or rates.dtype.kind != "f"
        or not ((rates > 0) & (rates < 1)).all()
    ):
        raise ValueError(
            "Expected padded boolean stop policies and interior accuracy rates"
        )
    counts = _multiplicity(decisions)
    q = rates.astype(np.float64, copy=False)[:, None]
    old = OLD_COEFFICIENT * q**DEPTH * (1 - q) ** (8 - DEPTH)
    regimes = np.stack((old, old[:, ::-1]))
    misses = np.maximum(4 + DEPTH[:, None] - HITS, 0)
    recent = q[:, None] ** HITS * (1 - q[:, None]) ** misses
    mass = (counts[:, None, None] * recent[:, :, None, :]) * regimes[
        :, :, None, :, None
    ]
    if not (abs(mass.sum((-3, -2, -1)) - 1) < 1e-12).all():
        raise ArithmeticError("Invalid terminal distribution")
    return mass
