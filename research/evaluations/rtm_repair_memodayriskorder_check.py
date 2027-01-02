"""Enumerate eight-policy conflict masks and exact within-tier audit shares."""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from numbers import Real

import numpy as np


def _probability(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 0.5:
        raise ValueError("Expected a probability in [0, 0.5]")
    return Fraction(str(value))


def _risks(switch):
    """Enumerate both old receipt errors and whether the current source flipped."""
    mass = [Fraction(0), Fraction(0)]
    wrong = mass.copy()
    for first, second, flipped in product((0, 1), repeat=3):
        weight = Fraction(1 if first else 4, 5) * Fraction(1 if second else 4, 5)
        weight *= switch if flipped else 1 - switch
        conflict = first ^ second
        mass[conflict] += weight
        if first != flipped:
            wrong[conflict] += weight
    return mass[1], wrong[1] / mass[1], wrong[0] / mass[0]


# Class order: any conflict, flagged agreement, stable agreement.
_TIERS = (
    (),
    ((0, 1, 2),),
    ((0,), (1, 2)),
    ((0, 1), (2,)),
    ((0,), (1,), (2,)),
)


@lru_cache(maxsize=1)
def _allocations(conflict_probability):
    """Average the numbers present and audited over all 256 individual masks."""
    present = [Fraction(0)] * 3
    selected = [[Fraction(0)] * 3 for _ in _TIERS]
    # Exchangeability within a uniformly shuffled tie lets the four flagged
    # records occupy positions 0 through 3 without loss of generality.
    for mask in product((False, True), repeat=8):
        counts = [0, 0, 0]
        weight = Fraction(1)
        for i, conflict in enumerate(mask):
            weight *= conflict_probability if conflict else 1 - conflict_probability
            counts[0 if conflict else 1 if i < 4 else 2] += 1
        for k, count in enumerate(counts):
            present[k] += count * weight
        for row, tiers in zip(selected, _TIERS, strict=True):
            budget = 3
            for tier in tiers:
                size = sum(counts[k] for k in tier)
                if not size:
                    continue
                take = min(budget, size)
                for k in tier:
                    row[k] += weight * Fraction(take * counts[k], size)
                budget -= take
                if not budget:
                    break
    return tuple(present), tuple(map(tuple, selected))


def independent(p, q):
    """Return expected correct assignments and probe counts, each per eight."""
    switch, cost = _probability(p), _probability(q)
    probability, conflict, changed = _risks(switch)
    _, _, stable = _risks(Fraction(0))
    risks = (conflict, changed, stable)
    population, choices = _allocations(probability)

    def worthwhile(risk):
        # Use exact comparisons for rational inputs. For a floating-point q,
        # compare at its own precision so the representable tie skips the call.
        if isinstance(q, (float, np.floating)):
            return q < type(q)(float(risk))
        return cost < risk

    # Risk is nonincreasing over the ranked tiers. Skipping a tie or loss
    # drops only a suffix and cannot free a slot for a more useful probe.
    optional = tuple(
        n if worthwhile(risk) else 0 for n, risk in zip(choices[-1], risks, strict=True)
    )
    rows = []
    for allocation in (*choices, optional):
        correct = sum(
            (total - n) * (1 - risk) + n * (1 - cost)
            for total, n, risk in zip(population, allocation, risks, strict=True)
        )
        rows.append((correct, sum(allocation)))
    return np.asarray(rows, dtype=np.float64)
