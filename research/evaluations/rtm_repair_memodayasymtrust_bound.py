"""R9736. Post-hoc certificate for the failed 3:1 source decision.

No fresh outcomes. Compute a support bound, not a bound on learned models.
"""

from fractions import Fraction
from itertools import product

import numpy as np
import rtm_repair_memodayasymtrust_data as m
import rtm_repair_memodaycopyplan_data as plan
from rtm_repair_memodaycausedp_exact import _children
from rtm_repair_memodaypartial_exact import _masses, _pool


def limits():
    # Enumerate terminal states separately from the recorded policy table.
    states = [
        s
        for s in product(range(9), range(9), range(5), range(5), range(5))
        if sum(s) + sum(s[2:]) == 8
    ]
    maximum = {}
    for s in states:
        denominator, *marked = _pool(_masses(s))
        candidates = []
        for j, p in enumerate(plan.posterior(s)):
            if j and not s[j - 1]:
                continue
            if p != Fraction(marked[j], denominator):
                raise ArithmeticError("Posterior mismatch")
            candidates.append((p, j))
        maximum[s] = max(candidates)
    return maximum


def report():
    previous = plan.read(9668)
    maximum = limits()
    states = [tuple(row) for row in previous["states"].tolist()]
    if set(maximum) != {s for s in states if sum(s) + sum(s[2:]) == 8}:
        raise ValueError("Terminal support mismatch")
    groups = []
    for policy in previous["actions"]:
        action = dict(zip(states, policy.tolist(), strict=True))
        paths = [(0,) * 5]
        for _ in range(8):
            paths = [
                v
                for s in paths
                for a, left, right in _children(s)
                if a == action[s]
                for v in (left, right)
            ]
        if len(paths) != 256 or sum(plan.mass(s) for s in paths) != 6:
            raise ValueError("Incomplete support")
        groups.append(set(paths))
    groups.append(set(maximum))
    peak = [max((maximum[s], s) for s in group) for group in groups]
    rows = sorted(maximum)
    result = {
        "states": np.array(rows),
        "maxProb": np.array([float(maximum[s][0]) for s in rows]),
        "witness": np.array([[*s, j] for (_, j), s in peak]),
        "peak": np.array([float(p) for (p, _), _ in peak]),
        "exceeds": np.array(
            [sum(maximum[s][0] > Fraction(3, 4) for s in group) for group in groups]
        ),
        "count": np.array(list(map(len, groups))),
    }
    return m.meta(
        9736,
        [9668, 9735],
        "Exploratory bound after seeing R9735. Three frozen plans then all feasible eight-read states. Compare fraction and integer likelihoods on every occupied class.",
        fractions=[str(p) for (p, _), _ in peak],
    ), result


if __name__ == "__main__":
    m.io.save(m.file(9736, "bound"), *report())
