"""R7383. Exact observation laws for spreading or concentrating repeat probes."""

from fractions import Fraction
from itertools import combinations, product
from math import prod

import numpy as np

_ENV = (
    (Fraction(19, 20), Fraction(13, 20), Fraction(72, 91)),
    (Fraction(13, 20), Fraction(19, 20), Fraction(0)),
)


def _joint(h, q, c, shared):
    """Enumerate the hidden rule, archive damage, fresh errors and copy choices."""
    two = np.full((4, 2, 2), Fraction(0))
    mismatch = Fraction(0)
    archive = (3 * h / 4, 3 * (1 - h) / 4, Fraction(1, 8), Fraction(1, 8))
    for world, damage in product(range(2), range(4)):
        history = damage ^ world
        for first, next2, next3 in product((0, 1), repeat=3):
            errors = prod(1 - q if bit else q for bit in (first, next2, next3))
            prior = archive[damage] * errors / 2
            for copy2, copy3 in product((0, 1), repeat=2):
                if shared and copy2 != copy3:
                    continue
                weight = prior * (c if copy2 else 1 - c)
                if not shared:
                    weight *= c if copy3 else 1 - c
                second = first if copy2 else next2
                third = first if copy3 else next3
                two[history, world ^ first, world ^ second] += weight
                if second != third:
                    mismatch += weight
    if two.sum() != 1:
        raise ValueError("Unnormalized probe outcomes")
    return two, mismatch


def _likelihood(pattern, rate):
    return prod(rate if bit else 1 - rate for bit in pattern)


def _prefer_probe(training, rate):
    """The decision rule always uses the independent-copy likelihoods."""
    conditional = {}
    for n in (3, 4):
        total = Fraction(0)
        for pattern in product((0, 1), repeat=n):
            past, probe = (_likelihood(pattern, p) for p in training)
            if probe >= past:
                total += _likelihood(pattern, rate) * (
                    1 if probe > past else Fraction(1, 2)
                )
        conditional[n] = total
    # All four-pair selections are equally likely. Exclude the current
    # pair, numbered zero, even if selected for two additional inspections.
    choices = list(combinations(range(8), 4))
    return sum(conditional[len(set(chosen) - {0})] for chosen in choices) / len(choices)


def laws():
    """Return the two-probe observational law and both three-probe scenarios."""
    tables, rates = [], []
    for shared in (False, True):
        row = []
        for h, q, c in _ENV:
            two, rate = _joint(h, q, c, shared)
            if tables and not np.array_equal(two, tables[0]):
                raise ValueError("Distinct two-probe observational laws")
            tables.append(two)
            row.append(rate)
        rates.append(row)
    source = [[_prefer_probe(rates[0], r) for r in row] for row in rates]
    return {
        "two": np.asarray(tables[:2], dtype=float),
        "rates": np.asarray(rates, dtype=float),
        "source": np.asarray(source, dtype=float),
    }
