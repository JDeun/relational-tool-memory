"""R7419. Rational replay of conflict sampling and conditional audit decisions."""

from fractions import Fraction as F
from itertools import product
from math import prod

import numpy as np

_HALF = F(1, 2)


def _allocation(n, k, priority, conflict):
    """Track conflicts in a reservoir of k selected slots while scanning n slots."""
    if not 1 <= k <= n or priority not in (0, 1, 2):
        raise ValueError("Invalid audit capacity or allocation order")
    law = [F(1)] + [F(0)] * k
    for seen in range(1, n + 1):
        new = [F(0)] * (k + 1)
        for count, old in enumerate(law):
            if not old:
                continue
            for bit, probability in enumerate((1 - conflict, conflict)):
                mass = old * probability
                if seen <= k:
                    new[count + bit] += mass
                    continue
                # Random replacement selects each old slot with probability
                # 1/seen. Priority replacement always evicts a lower tier.
                opposite = k - count if bit else count
                if not opposite:
                    new[count] += mass
                    continue
                preferred = 1 if priority == 0 else 0
                swap = F(opposite, seen) if priority == 1 else F(bit == preferred)
                new[count] += mass * (1 - swap)
                new[count + 2 * bit - 1] += mass * swap
        law = new
    if sum(law) != 1:
        raise ValueError("Lost probability in the audit reservoir")
    return law


def _channel(h, q, copy, accuracy):
    """Return P(conflict) and P(audit matches H | agreement or conflict)."""
    mass = [F(0), F(0)]
    same = [F(0), F(0)]
    for history, first, audit in product((0, 1), repeat=3):
        weight = (h if history else 1 - h) * (q if first else 1 - q)
        weight *= accuracy if audit else 1 - accuracy
        conflict = history ^ first
        mass[conflict] += weight
        same[conflict] += weight * (
            copy * (first == history) + (1 - copy) * (audit == history)
        )
    return mass[1], tuple(x / y for x, y in zip(same, mass, strict=True))


def _prefer(first, second):
    return _HALF if first == second else F(first > second)


def _likelihood(bits, conflicts, rates):
    probabilities = [rates[1]] * conflicts + [rates[0]] * (len(bits) - conflicts)
    return prod(p if hit else 1 - p for hit, p in zip(bits, probabilities, strict=True))


def _conditional(k, conflicts, channels):
    """Integrate ordered audit strings, including agreement evidence for copy bias."""
    totals = np.full((len(channels), 2, 3), F(0), dtype=object)
    for bits in product((0, 1), repeat=k):
        # One unknown copy rate is shared by all positions. Integrate over
        # this rate after multiplying the individual probabilities.
        laws = [
            (_likelihood(bits, conflicts, h), _likelihood(bits, conflicts, q))
            for h, q in channels
        ]
        blind = _prefer(*(sum(column) for column in zip(*laws, strict=True)))
        majority = _prefer(2 * sum(bits[:conflicts]), conflicts)
        for i, law in enumerate(laws):
            oracle = _prefer(*law)
            for env, prob in enumerate(law):
                for j, decision in enumerate((majority, blind, oracle)):
                    totals[i, env, j] += prob * decision
    return totals


def reference():
    """P(select H | target conflict), with the target operation entirely excluded."""
    h, q = F(19, 20), F(13, 20)
    channels = []
    for i in range(5):
        conflict, left = _channel(h, q, F(i, 4), F(9, 10))
        other, right = _channel(q, h, F(i, 4), F(9, 10))
        if conflict != other or left[0] != right[0]:
            raise ValueError("Unexpected environmental signal in an agreement")
        channels.append((left, right))
    result = np.zeros((4, 3, 5, 2, 3), dtype=float)
    for k in range(1, 5):
        patterns = [_conditional(k, c, channels) for c in range(k + 1)]
        for priority in range(3):
            mass = _allocation(14, k, priority, conflict)
            result[k - 1, priority] = sum(
                p * x for p, x in zip(mass, patterns, strict=True)
            )
    return result
