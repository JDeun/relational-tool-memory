"""SPOONBILL. Exact finite comparison of orders for two optional reads.

q is the probability of B. A positive response requires probability > 1/2.
The decision rule sees q, the endpoints, the masses and the costs before
the first read. It sees a realized value only after paying for it.
"""

import json
from fractions import Fraction
from itertools import product
from typing import NamedTuple

MASSES = {
    "uniform": (1, 1, 1),
    "middle": (1, 6, 1),
    "outer": (3, 1, 3),
    "low": (6, 1, 1),
    "high": (1, 1, 6),
}
COSTS = (1, 2, 4)
METHODS = ("firstA", "firstB", "likely", "cheap", "sourcePerCost", "stopPerCost")
SCOPES = ("all", "equalCost", "equalDistribution")
VALUES = range(3)


class Plan(NamedTuple):
    first: int
    free: bool
    stops: tuple[bool, ...]
    reads: tuple[tuple[int, ...], ...]
    wrong: int


def decision(q8, u4, v4, a2, b2):
    """The suffixes give denominators. Compare the scaled score to 32/64."""
    return 16 * u4 + (v4 - u4) * ((8 - q8) * a2 + q8 * b2) > 32


def reference(q8, u4, v4, a2, b2):
    q = Fraction(q8, 8)
    u, v = Fraction(u4, 4), Fraction(v4, 4)
    a, b = Fraction(a2, 2), Fraction(b2, 2)
    return u + (v - u) * ((1 - q) * a + q * b) > Fraction(1, 2)


def schedule(q8, u4, v4, first):
    """Enumerate the decision tree in first-read, second-read order.

    Unknown inputs can be bounded by their endpoints because the output
    probability is affine with coefficients of the same sign. Verify both
    the classification and the earliest possible exit on all nine leaves.
    """
    if first not in (0, 1):
        raise ValueError("Expected A or B")
    weight = 8 - q8 if first else q8
    free = (u4 > 2) == (v4 > 2)
    stops, reads, truth = [], [], set()
    wrong = 0
    for i in VALUES:
        left = decision(weight, u4, v4, i, 0)
        right = decision(weight, u4, v4, i, 2)
        stop = not free and left == right
        stops.append(stop)
        n = 0 if free else 1 if stop else 2
        branch = set()
        for j in VALUES:
            if free:
                predicted = u4 > 2
            elif stop:
                predicted = left
            else:
                predicted = decision(weight, u4, v4, i, j)
            a, b = (j, i) if first else (i, j)
            actual = reference(q8, u4, v4, a, b)
            branch.add(actual)
            wrong += predicted != actual
        if not free and stop != (len(branch) == 1):
            raise ArithmeticError("First-read exit disagrees with exhaustive search")
        truth.update(branch)
        reads.append((n, n, n))
    if free != (len(truth) == 1):
        raise ArithmeticError("Zero-read exit disagrees with exhaustive search")
    return Plan(first, free, tuple(stops), tuple(reads), wrong)


def expected(plan, masses, costs):
    """Return (probability of exactly one read, expected total cost)."""
    first, second = plan.first, 1 - plan.first
    a, b = masses[first], masses[second]
    x, y = costs[first], costs[second]
    stop = Fraction(sum(m for m, t in zip(a, plan.stops, strict=True) if t), sum(a))
    # Direct summation uses realized branches only in the audit.
    prices = (0, x, x + y)
    total = sum(
        a[i] * b[j] * prices[plan.reads[i][j]] for i, j in product(VALUES, repeat=2)
    )
    cost = Fraction(total, sum(a) * sum(b))
    if cost != (0 if plan.free else x + (1 - stop) * y):
        raise ArithmeticError("Mass-weighted cost disagrees with the stop-rate formula")
    return stop, cost


def choices(q8, costs, stop):
    """Return the first field (A=0, B=1) using only ex ante information."""
    x, y = costs
    pa, pb = stop
    return {
        "firstA": 0,
        "firstB": 1,
        "likely": int(q8 > 8 - q8),
        "cheap": int(y < x),
        "sourcePerCost": int(q8 * x > (8 - q8) * y),
        "stopPerCost": int(pb * x > pa * y),
    }


def new_group():
    return {
        "conditions": 0,
        "predictionsPerMethod": 0,
        "free": 0,
        "equalExpectedCost": 0,
        "policies": {
            k: {"worse": 0, "wrong": 0, "maxRegret": Fraction(0)} for k in METHODS
        },
    }


def record(group, examples, plans, chosen, prices, context):
    optimum = int(prices[1] < prices[0])
    group["conditions"] += 1
    group["predictionsPerMethod"] += 9
    group["free"] += plans[0].free
    group["equalExpectedCost"] += prices[0] == prices[1]
    for method, first in chosen.items():
        stats = group["policies"][method]
        regret = prices[first] - prices[optimum]
        stats["wrong"] += plans[first].wrong
        stats["worse"] += regret > 0
        if regret > stats["maxRegret"]:
            stats["maxRegret"] = regret
            examples[method] = {
                **context,
                "first": "AB"[first],
                "optimal": "AB"[optimum],
                "regret": str(regret),
            }


def study():
    groups = {k: new_group() for k in SCOPES}
    examples = {k: dict.fromkeys(METHODS) for k in SCOPES}
    for q, u, v in product(range(1, 8), range(5), range(5)):
        plans = tuple(schedule(q, u, v, i) for i in (0, 1))
        for a, b in product(MASSES, repeat=2):
            masses = (MASSES[a], MASSES[b])
            for costs in product(COSTS, repeat=2):
                rates, prices = zip(
                    *(expected(plan, masses, costs) for plan in plans), strict=True
                )
                chosen = choices(q, costs, rates)
                context = {
                    "q": str(Fraction(q, 8)),
                    "u": str(Fraction(u, 4)),
                    "v": str(Fraction(v, 4)),
                    "distributions": [a, b],
                    "costs": costs,
                    "oneRead": list(map(str, rates)),
                    "expectedCosts": list(map(str, prices)),
                }
                for key, selected in (
                    ("all", True),
                    ("equalCost", costs[0] == costs[1]),
                    ("equalDistribution", a == b),
                ):
                    if selected:
                        record(
                            groups[key], examples[key], plans, chosen, prices, context
                        )
    for group in groups.values():
        for stats in group["policies"].values():
            stats["maxRegret"] = str(stats["maxRegret"])
    return {
        "summary": groups,
        "examples": examples,
        "masses": MASSES,
        "order": ["A", "B"],
        "values": ["0", "1/2", "1"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
