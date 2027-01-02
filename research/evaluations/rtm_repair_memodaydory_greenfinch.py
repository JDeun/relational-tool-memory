"""GREENFINCH. Exact value of fixed, initially selected and sequential projections."""

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import prod

SIGNS = (-1, 1)
NAMES = ("V0", "V1", "W0", "W1")
PREFIX = 6
BASE = 32


def case(b0, b1, r, c):
    """Return prior numerator, target and channel means in units of 9/16."""
    v = (b1, b0) if c == 1 else (0, 0)
    w = (-b1, -b0) if c == -1 else (0, 0)
    return (
        2 if c == 1 else 1,
        b1 if r == 1 else b0,
        (b0, b1, r, r, r, c, *v, *w),
    )


def channel(reports, means):
    return prod(16 + 9 * y * m for y, m in zip(reports, means, strict=True))


def complete(prefix):
    """Mass by four-report completion and answer on a common integer scale."""
    latent = []
    for bits in product(SIGNS, SIGNS, SIGNS, (1, -1, 0)):
        prior, answer, means = case(*bits)
        weight = prior * channel(prefix, means[:PREFIX])
        latent.append((weight, answer, means[PREFIX:]))
    table = {}
    for tail in product(SIGNS, repeat=len(NAMES)):
        masses = {-1: 0, 1: 0}
        for weight, answer, means in latent:
            masses[answer] += weight * channel(tail, means)
        table[tail] = (masses[-1], masses[1])
    assert sum(map(sum, table.values())) == sum(w for w, _, _ in latent) * BASE ** len(
        NAMES
    )
    return table


def decision(masses):
    negative, positive = masses
    return (1, positive) if positive >= negative else (-1, negative)


def frontier(table):
    """Optimize within one initial observation, without seeing unread signs."""
    size = len(next(iter(table)))
    empty = (0,) * size

    def children(state, j):
        return tuple(state[:j] + (x,) + state[j + 1 :] for x in SIGNS)

    @cache
    def mass(state):
        if 0 not in state:
            return table[state]
        x, y = children(state, state.index(0))
        a, b = mass(x)
        c, d = mass(y)
        return a + c, b + d

    @cache
    def adaptive(state, left):
        # Stop is always allowed. Maximize after summing both possible signs
        # for a given next action, never the other way around.
        best = decision(mass(state))[1]
        if left:
            for j, x in enumerate(state):
                if x == 0:
                    value = sum(adaptive(t, left - 1) for t in children(state, j))
                    best = max(best, value)
        return best

    fixed = {}
    for k in range(size + 1):
        for subset in combinations(range(size), k):
            hits = 0
            for signs in product(SIGNS, repeat=k):
                state = list(empty)
                for j, x in zip(subset, signs, strict=True):
                    state[j] = x
                hits += decision(mass(tuple(state)))[1]
            fixed[subset] = hits
    return fixed, [adaptive(empty, k) for k in range(size + 1)]


def study():
    width = len(NAMES)
    budgets = range(width + 1)
    global_fixed = Counter()
    initial = [0] * (width + 1)
    sequential = [0] * (width + 1)
    total = 0
    for prefix in product(SIGNS, repeat=PREFIX):
        table = complete(prefix)
        total += sum(map(sum, table.values()))
        fixed, adaptive = frontier(table)
        global_fixed.update(fixed)
        for k in budgets:
            initial[k] += max(score for s, score in fixed.items() if len(s) <= k)
            sequential[k] += adaptive[k]
    assert total == 32 * BASE ** (PREFIX + width)
    rows = {}
    for k in budgets:
        # The global subset is selected only after integrating every prefix.
        candidates = (s for s in global_fixed if len(s) <= k)
        best = max(candidates, key=global_fixed.get)
        assert global_fixed[best] <= initial[k] <= sequential[k] <= total
        rows[k] = {
            "fixed": Fraction(global_fixed[best], total),
            "fixed_subset": [NAMES[i] for i in best],
            "initial": Fraction(initial[k], total),
            "adaptive": Fraction(sequential[k], total),
        }
    for k in (0, width):
        assert rows[k]["fixed"] == rows[k]["initial"] == rows[k]["adaptive"]
    gain_full = rows[width]["fixed"] - rows[0]["fixed"]
    gain_two = rows[2]["adaptive"] - rows[2]["initial"]
    return {
        "rows": rows,
        "full_accuracy": rows[width]["fixed"],
        "baseline_accuracy": rows[0]["fixed"],
        "gain_full": gain_full,
        "gain_two": gain_two,
        "full_beats_initial": gain_full > 0,
        "adaptive_beats_initial_at_two": gain_two > 0,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
