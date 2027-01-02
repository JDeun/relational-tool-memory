"""VIOLET. A correction request can itself reveal a sensor error."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_daisy as d
import rtm_repair_memodaydory_orchid as o

N = 6
METHODS = ("free", "independent", "early", "cover")
# Hazard units with the 1/2 probability of selecting an axis included.
UNIT = 480
MEAN = (36, 50)  # 3/40 for role and 5/48 for wire


def weights(state):
    """Numerators for the original observations in DAISY's latent order."""
    a, b, i, j = state
    return tuple(
        (4 - r * c) * 4 ** (i if r > 0 else a - i) * 2 ** (j if c > 0 else b - j)
        for r, c in d.STATES
    )


def decision(w):
    options = []
    for a in (0, 1, 2):
        rows = d.branches(w, a)
        score = 20 * sum(max(row) for row in rows) - (a > 0) * sum(w)
        options.append((score, [a, [1 if y > x else -1 for x, y in rows]]))
    return max(options, key=lambda item: item[0])[1]


def masses(n, initial, state, independent=False):
    """Joint mass of this observed path and each possible request.

    The final entry is total mass before the request, including no request.
    The common denominator is 16 * 15**n * UNIT.
    """
    w = weights(state)
    factor = 5 ** (n - state[0]) * 3 ** (n - state[1])
    events = []
    for axis in range(2):
        if independent:
            value = MEAN[axis] * sum(w)
        else:
            value = sum(
                v * (15 if z[axis] == 2 * initial[axis] - 1 else 120)
                for z, v in zip(d.STATES, w, strict=True)
            )
        events.append(factor * value)
    return (*events, factor * UNIT * sum(w))


def solve(grid, initial, method, fee):
    """Optimize with the selected hazard, then price the frozen tree under truth."""
    if method not in METHODS:
        raise ValueError("unrecognized planning assumption")
    n = len(grid) - 1
    root = (1, 1, *initial)
    shifts = ((1 - 2 * initial[0], 0), (0, 1 - 2 * initial[1]), (0, 0))

    @cache
    def actual(state):
        return masses(n, initial, state)

    @cache
    def forecast(state):
        if method == "independent":
            return masses(n, initial, state, True)
        return actual(state)

    @cache
    def later(state, edit):
        if o.constant(grid, state, shifts[edit]):
            return 0, None
        # This mass includes the probability of the request given the hidden
        # signs. Summing the two child values conditions on that information.
        options = []
        for a, lo, hi in o.children(n, state):
            u, left = later(lo, edit)
            v, right = later(hi, edit)
            options.append((u + v, [a, left, right]))
        value, subtree = min(options, key=lambda item: item[0])
        return value + 2 * forecast(state)[edit], subtree

    @cache
    def before(state):
        best = None
        if o.constant(grid, state, shifts[-1]):
            role, wire = (later(state, e) for e in (0, 1))
            if method != "cover" or (role[1] is None and wire[1] is None):
                value = sum(
                    cost + fee * forecast(state)[e] * (branch is not None)
                    for e, (cost, branch) in enumerate((role, wire))
                )
                best = value, [-1, role[1], wire[1]]
                if method == "early" or not value:
                    return best
        for a, lo, hi in o.children(n, state):
            u, left = before(lo)
            v, right = before(hi)
            value = forecast(state)[-1] + u + v
            if best is None or value < best[0]:
                best = value, [a, left, right]
        if best is None:
            raise ArithmeticError("no legal stop or continuation")
        return best

    # No replanning in this traversal, even for the independent comparator.
    counts = [0, 0, 0]

    def charge(state, tree, edit=-1):
        if tree is None:
            return
        a, left, right = tree
        if a == -1:
            for e, branch in enumerate((left, right)):
                if branch is not None:
                    counts[2] += actual(state)[e]
                    charge(state, branch, e)
            return
        counts[int(edit != -1)] += actual(state)[edit]
        _, lo, hi = next(step for step in o.children(n, state) if step[0] == a)
        charge(lo, left, edit)
        charge(hi, right, edit)

    objective, tree = before(root)
    charge(root, tree)
    if (
        method != "independent"
        and objective != counts[0] + 2 * counts[1] + fee * counts[2]
    ):
        raise ArithmeticError("true planning objective disagrees with replay")
    before.cache_clear()
    later.cache_clear()
    return counts, tree


def evaluate(n=N):
    grid = [
        [decision(weights((n, n, i, j))) for j in range(n + 1)] for i in range(n + 1)
    ]
    scenarios = []
    for fee in (0, 3, 12):
        for method in METHODS:
            trees = {}
            totals = []
            for x, y in product((0, 1), repeat=2):
                counts, tree = solve(grid, (x, y), method, fee)
                trees[f"{x}{y}"] = tree
                totals.append(counts)
            before, after, resume = [
                Q(sum(column), 16 * 15**n * UNIT)
                for column in zip(*totals, strict=True)
            ]
            if not (0 <= resume <= after <= 2 * (n - 1) - before):
                raise ArithmeticError("inconsistent measurement counts")
            scenarios.append(
                {
                    "L": fee,
                    "method": method,
                    "cost": str(before + 2 * after + fee * resume),
                    "before": str(before),
                    "after": str(after),
                    "resume": str(resume),
                    "trees": trees,
                }
            )
    return {"grid": grid, "scenarios": scenarios}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":")))
