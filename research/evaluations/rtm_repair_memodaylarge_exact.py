"""Exact loss by true mechanism for the five frozen ninth-probe policies.

Use the actual thresholded decisions of the mixture policy even when
conditioning on one mechanism. Neither the reported information gains nor
the mixture's path weights enter this calculation.
"""

from fractions import Fraction
from functools import cache
from math import comb

import numpy as np


def _finite(states, ranks, bits, query, decisions):
    """Follow each generating state to its unique adaptive transcript."""
    match = np.ones((len(states), len(bits)), dtype=bool)
    for sites, answers in zip(ranks.T, bits.T, strict=True):
        match &= states[:, sites] == answers
    if not np.all(match.sum(axis=1) == 1):
        raise ValueError("Each state must identify one eight-reply path")
    paths = match.argmax(axis=1)
    rows = np.arange(len(states))
    result = np.empty((5, 2))
    for arm in range(5):
        sites = query[paths, arm]
        ask = sites >= 0
        reply = np.zeros(len(states), dtype=int)
        reply[ask] = states[rows[ask], sites[ask]]
        actions = decisions[paths, arm, reply]
        result[arm] = (np.count_nonzero(actions != states) / len(states), ask.mean())
    return result


@cache
def _weights(width, positives):
    """Mass of one specified reply stream and joint mass with one unseen one."""
    free = 32 - width
    mass = joint = Fraction()
    for left in range(free + 1):
        total = positives + left
        # Each interior total occurs twice among 64 cuts with both initial
        # bits. Conditional on that total, every subset is equally likely.
        copies = 1 if total in (0, 32) else 2
        weight = Fraction(copies * comb(free, left), 64 * comb(32, total))
        mass += weight
        joint += weight * Fraction(left, free)
    return mass, joint


def _shuffled(ranks, bits, query, decisions):
    """Integrate over all permutations with exact rational transcript masses."""
    result = np.empty((5, 2))
    for arm in range(5):
        mass = mistakes = paid = Fraction()
        for path, site in enumerate(query[:, arm]):
            ask = site >= 0
            known = dict(zip(ranks[path].tolist(), bits[path].tolist(), strict=True))
            for reply in range(2 if ask else 1):
                if ask:
                    known[int(site)] = reply
                weight, joint = _weights(len(known), sum(known.values()))
                mass += weight
                if ask:
                    paid += weight
                action = decisions[path, arm, reply]
                wrong = sum(int(action[i]) != value for i, value in known.items())
                unseen_ones = int(action.sum()) - sum(int(action[i]) for i in known)
                unseen_zeros = 32 - len(known) - unseen_ones
                # Each unseen rank has the same joint positive mass. A
                # prediction of one errs on its complementary mass.
                mistakes += (
                    wrong * weight
                    + unseen_ones * (weight - joint)
                    + unseen_zeros * joint
                )
        if mass != 1:
            raise ValueError("Shuffled transcripts fail to partition probability one")
        result[arm] = (float(mistakes), float(paid))
    return result


def expected(table, plan):
    """Return [line, one exception, shuffled] x five arms x [errors, extra, cost].

    Arm order is stop, best, uncertain, first, selective. Costs count one
    mistake per wrong rank and half a mistake for the optional probe.
    """
    ranks, bits = table["ranks"], table["bits"]
    query = np.column_stack((np.full(256, -1), plan["choice"]))
    if (
        ranks.shape != (256, 8)
        or bits.shape != ranks.shape
        or query.shape != (256, 5)
        or ranks.dtype.kind not in "iu"
        or query.dtype.kind not in "iu"
        or not np.isin(bits, (0, 1)).all()
        or np.any((ranks < 0) | (ranks >= 32))
        or np.any(np.diff(np.sort(ranks, axis=1), axis=1) == 0)
        or np.any((query < -1) | (query >= 32))
        or np.any(query[:, :, None] == ranks[:, None, :])
    ):
        raise ValueError("Invalid eight-probe paths or optional query ranks")

    base = np.round(table["posterior"], 12) > 0.5
    decisions = np.broadcast_to(base[:, None, None, :], (256, 5, 2, 32)).copy()
    row, arm = np.nonzero(query >= 0)
    after = plan["after"][row, query[row, arm]]
    if not np.isfinite(table["posterior"]).all() or not np.isfinite(after).all():
        raise ValueError("Missing probabilities for a selected decision")
    decisions[row, arm] = np.round(after, 12) > 0.5

    cuts = np.arange(32) < np.arange(1, 33)[:, None]
    line = np.vstack((cuts, ~cuts))
    # Preserve generating-state multiplicities when two different flips
    # produce the same pattern. Each of the 64*32 choices has equal mass.
    exception = (line[:, None] ^ np.eye(32, dtype=bool)).reshape(-1, 32)
    args = ranks, bits, query, decisions
    result = np.empty((3, 5, 3))
    result[0, :, :2] = _finite(line, *args)
    result[1, :, :2] = _finite(exception, *args)
    result[2, :, :2] = _shuffled(*args)
    result[:, :, 2] = result[:, :, 0] + 0.5 * result[:, :, 1]
    return result
