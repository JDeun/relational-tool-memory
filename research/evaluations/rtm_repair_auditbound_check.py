"""R7428. Conditional audit distributions from exact copied-position paths."""

from fractions import Fraction as F
from itertools import combinations, product

import numpy as np
from rtm_repair_conflictaudit_counts import _channel


def _selection(size, conflict):
    """Count eligible slots and fill the two three-audit allocations."""
    if size < 3:
        raise ValueError("Three distinct audit sites are required")
    pool = [F(1)]
    for _ in range(size):
        updated = [F(0)] * (len(pool) + 1)
        for d, p in enumerate(pool):
            updated[d] += (1 - conflict) * p
            updated[d + 1] += conflict * p
        pool = updated
    selected = np.full((2, 4), F(0), dtype=object)
    for d, p in enumerate(pool):
        selected[0, min(d, 3)] += p
        # Reserve one agreement if one exists. Use a third conflict only
        # when all candidates disagree.
        selected[1, 3 if d == size else min(2, d)] += p
    return selected


def _paths(m, copied, rates):
    """First m positions are conflicts. A copied Q matches H only elsewhere."""
    choices = tuple(combinations(range(3), copied))
    outcome = np.full((m + 1, 4 - m), F(0), dtype=object)
    for selected in choices:
        for fresh in product((0, 1), repeat=3 - copied):
            draws = iter(fresh)
            probability = F(1, len(choices))
            hits = [0, 0]
            for j in range(3):
                conflict = j < m
                if j in selected:
                    hit = int(not conflict)
                else:
                    hit = next(draws)
                    chance = rates[int(conflict)]
                    probability *= chance if hit else 1 - chance
                hits[int(not conflict)] += hit
            outcome[tuple(hits)] += probability
    if outcome.sum() != 1:
        raise ValueError("Invalid conditional copy distribution")
    return outcome


def reference():
    """Return counts and conditional masses by assignment, environment and copies."""
    states = np.array(
        [(m, u, v) for m in range(4) for u in range(m + 1) for v in range(4 - m)]
    )
    law = np.zeros((2, 2, 4, len(states)), dtype=np.float64)
    for env, (h, q) in enumerate(((19, 13), (13, 19))):
        conflict, rates = _channel(F(h, 20), F(q, 20), F(0), F(9, 10))
        allocation = _selection(14, conflict)
        for copied, m in product(range(4), repeat=2):
            conditional = _paths(m, copied, rates).ravel()
            law[:, env, copied, states[:, 0] == m] = (
                allocation[:, m, None] * conditional
            )
    return states, law
