"""SPRIT. Exact policy values with and without paired error information.

Trees '0'/'1' act immediately. 'a/b' requests one observation and branches
on its value. A two-digit branch spends a second call and uses that digit.
All reported probabilities, prices and mixture weights are rational.
"""

import json
from fractions import Fraction as Q
from itertools import combinations, product
from typing import NamedTuple

BIT = (0, 1)
LEAF = ("0", "1")
BRANCH = LEAF + ("00", "01", "10", "11")
TREES = LEAF + tuple(a + "/" + b for a, b in product(BRANCH, repeat=2))
ERRORS = tuple(Q(i, 16) for i in (0, 2, 4, 6, 7, 8))
DRIFT = (Q(1, 16), Q(3, 8))
COPY = (Q(0), Q(3, 4))
PRICES = (Q(0), Q(1, 128), Q(1, 64), Q(1, 16))


def act(tree, one, two):
    if tree in LEAF:
        return int(tree), 0
    branch = tree.split("/")[one]
    if len(branch) == 1:
        return int(branch), 1
    return int(branch[two]), 2


def channel(d, copied):
    for one, two in product(BIT, repeat=2):
        p1 = Q(1 if one != d else 3, 4)
        fresh = Q(1 if two != d else 7, 8)
        yield one, two, p1 * (copied * int(one == two) + (1 - copied) * fresh)


def distribution(e, d, x, copied):
    masses = {(0, 0): 1 - e - d + x, (1, 0): e - x, (0, 1): d - x, (1, 1): x}
    if min(masses.values()) < 0:
        raise ValueError("Incompatible common-error mass")
    outcomes = {(a, b, y): Q(0) for a, b, y in product(BIT, repeat=3)}
    for (mistake, flip), mass in masses.items():
        for a, b, w in channel(flip, copied):
            outcomes[a, b, mistake ^ flip] += mass * w
    if sum(outcomes.values()) != 1:
        raise ArithmeticError("Probability sum")
    return outcomes


def evaluate(law, tree):
    correct = calls = Q(0)
    for (a, b, y), mass in law.items():
        bit, cost = act(tree, a, b)
        correct += mass * (bit == y)
        calls += mass * cost
    return correct, calls


class Line(NamedTuple):
    tree: str
    calls: Q
    left: Q
    right: Q

    def at(self, t):
        return (1 - t) * self.left + t * self.right

    def worst(self):
        return min(self.left, self.right)


def world(e, d, rho):
    lo = max(Q(0), e + d - 1)
    hi = min(e, d)
    t = (e * d - lo) / (hi - lo) if lo < hi else Q(0)
    p, q, r = [distribution(e, d, x, rho) for x in (lo, hi, e * d)]
    lines = []
    for tree in TREES:
        low, calls = evaluate(p, tree)
        high, again = evaluate(q, tree)
        row = Line(tree, calls, low, high)
        if calls != again or evaluate(r, tree) != (row.at(t), calls):
            raise ArithmeticError("Calls should not identify an association")
        lines.append(row)
    return lo, hi, t, lines


def choose(lines, objective):
    return min(lines, key=lambda v: (-objective(v), v.calls, v.tree))


def blend(lines):
    """Maximize the smaller endpoint payoff. At most two trees are needed."""
    single = choose(lines, Line.worst)
    best = single.worst()
    pair = [single.tree, single.tree, Q(1)]
    for a, b in combinations(lines, 2):
        da, db = a.left - a.right, b.left - b.right
        if da * db >= 0:
            continue
        p = -db / (da - db)
        payoff = p * a.left + (1 - p) * b.left
        if payoff > best:
            best = payoff
            pair = [a.tree, b.tree, p]
    # At the kink any active slopes used in a mixture must admit a common
    # supporting prior. Find it as the intersection of half intervals.
    lo, hi = Q(0), Q(1)
    for row in lines:
        slope = row.right - row.left
        if slope > 0:
            hi = min(hi, (best - row.left) / slope)
        elif slope < 0:
            lo = max(lo, (best - row.left) / slope)
        elif row.left > best:
            raise ArithmeticError("Invalid flat support")
    if lo > hi or max(row.at(lo) for row in lines) != best:
        raise ArithmeticError("Mixed upper certificate failed")
    return best, pair, lo


def solve(e, d, rho):
    low, high, t, lines = world(e, d, rho)
    baseline = max(row.at(t) for row in lines if not row.calls)
    boundary = max((row.at(t) - baseline) / row.calls for row in lines if row.calls)
    out = []
    for cost in PRICES:
        net = [
            Line(
                row.tree,
                row.calls,
                row.left - cost * row.calls,
                row.right - cost * row.calls,
            )
            for row in lines
        ]

        def empirical(row):
            return row.at(t)

        def entry(row, price=cost):
            return {
                "tree": row.tree,
                "calls": row.calls,
                "hitIndependent": row.at(t) + price * row.calls,
                "utilityIndependent": row.at(t),
                "worst": row.worst(),
                "left": row.left,
                "right": row.right,
            }

        indep = choose(net, empirical)
        robust = choose(net, Line.worst)
        best, mixture, prior = blend(net)
        one = choose([row for row in net if row.calls == 1], empirical)
        two = choose([row for row in net if row.calls == 2], empirical)
        if (indep.calls > 0) != (cost < boundary) or best < robust.worst():
            raise ArithmeticError("Inconsistent policy or threshold")
        out.append(
            {
                "price": cost,
                "independent": entry(indep),
                "deterministic": entry(robust),
                "zero": entry(choose([row for row in net if not row.calls], empirical)),
                "one": entry(one),
                "two": entry(two),
                "mixedValue": best,
                "mixture": mixture,
                "supportX": low + prior * (high - low),
            }
        )
    return {
        "e": e,
        "d": d,
        "copy": rho,
        "minX": low,
        "maxX": high,
        "callThreshold": boundary,
        "policies": out,
    }


def report():
    rows = [solve(e, d, rho) for e, d, rho in product(ERRORS, DRIFT, COPY)]
    cells = [r for item in rows for r in item["policies"]]
    return {
        "trees": len(TREES),
        "cases": rows,
        "robustGain": sum(
            r["deterministic"]["worst"] > r["independent"]["worst"] for r in cells
        ),
        "mixedGain": sum(r["mixedValue"] > r["deterministic"]["worst"] for r in cells),
        "maxIndependentPenalty": max(
            r["deterministic"]["worst"] - r["independent"]["worst"] for r in cells
        ),
        "maxMixGain": max(r["mixedValue"] - r["deterministic"]["worst"] for r in cells),
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, indent=2, sort_keys=True))
