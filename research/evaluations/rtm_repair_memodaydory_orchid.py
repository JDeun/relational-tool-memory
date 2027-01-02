"""ORCHID. Buy measurements before or after a possible initial-record correction."""

import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from pathlib import Path

SCENARIOS = tuple(
    (h, beta, fee)
    for h in (Q(0), Q(1, 8), Q(1, 2), Q(1))
    for beta, fee in ((1, 0), (1, 8), (4, 0), (4, 8), (4, 64))
)
EXPORT = (Q(1, 2), 4, 8)
METHODS = ("free", "early", "cover")
FIELDS = ("cost", "before", "after", "resume")


def mass(n, state):
    """Original prefix likelihood on the common denominator 8 * 4**(2*n).

    State holds numbers of observations, then numbers of positives, on each
    axis. It includes both initial signs. No multiplicity for an ordered path.
    """
    a, b, i, j = state
    total = sum(
        (2 + r * c) * 3 ** ((i if r > 0 else a - i) + (j if c > 0 else b - j))
        for r, c in product((-1, 1), repeat=2)
    )
    return total * 4 ** (2 * n - a - b)


def children(n, state):
    a, b, i, j = state
    if a < n:
        yield 0, (a + 1, b, i, j), (a + 1, b, i + 1, j)
    if b < n:
        yield 1, (a, b + 1, i, j), (a, b + 1, i, j + 1)


def constant(grid, state, delta):
    """Every completion must agree on the action AND its answer branches."""
    n = len(grid) - 1
    a, b, i, j = state
    i, j = i + delta[0], j + delta[1]
    rule = grid[i][j]
    return all(
        grid[x][y] == rule
        for x in range(i, i + n - a + 1)
        for y in range(j, j + n - b + 1)
    )


def solve_initial(grid, x, y, scenarios):
    n = len(grid) - 1
    root = (1, 1, x, y)
    shifts = ((1 - 2 * x, 0), (0, 1 - 2 * y), (0, 0))

    # -1 selects the unchanged policy. Only the policy grid is shifted.
    @cache
    def settled(state, edit):
        return constant(grid, state, shifts[edit])

    @cache
    def weight(state):
        return mass(n, state)

    @cache
    def moves(state):
        return tuple(children(n, state))

    @cache
    def later(state, edit):
        if settled(state, edit):
            return 0, -1
        value, axis = min(
            (later(lo, edit)[0] + later(hi, edit)[0], a) for a, lo, hi in moves(state)
        )
        return value + weight(state), axis

    def tree(state, before, edit=-1):
        axis = before(state)[-1] if edit == -1 else later(state, edit)[-1]
        if axis == -1:
            if edit != -1:
                return None
            return [-1, tree(state, before, 0), tree(state, before, 1)]
        _, lo, hi = next(m for m in moves(state) if m[0] == axis)
        return [axis, tree(lo, before, edit), tree(hi, before, edit)]

    def plan(scenario, method):
        h, beta, fee = scenario
        # Both edits have probability h/2. Values below are unnormalized,
        # scaled by the common likelihood denominator and this extra factor.
        factor = 2 * h.denominator

        @cache
        def before(state):
            w = weight(state)
            best = None
            if settled(state, -1):
                post = [later(state, e)[0] for e in (0, 1)]
                if method != "cover" or not any(post):
                    after = h.numerator * sum(post)
                    resume = h.numerator * w * sum(t > 0 for t in post)
                    best = (beta * after + fee * resume, 0, after, resume, -1)
                    if method != "free" or not after:
                        return best
            for a, lo, hi in moves(state):
                lft, rgt = before(lo), before(hi)
                cost = factor * w + lft[0] + rgt[0]
                # Strict comparison preserves stop, then role, then wire.
                if best is None or cost < best[0]:
                    best = (
                        cost,
                        factor * w + lft[1] + rgt[1],
                        lft[2] + rgt[2],
                        lft[3] + rgt[3],
                        a,
                    )
            if best is None:
                raise ArithmeticError("an exhausted rectangle must be constant")
            return best

        raw = before(root)
        encoded = (
            tree(root, before) if method == "free" and scenario == EXPORT else None
        )
        before.cache_clear()
        return tuple(Q(v, factor * 8 * 4 ** (2 * n)) for v in raw[:4]), encoded

    totals = {}
    exported = None
    for scenario in scenarios:
        for method in METHODS:
            values, encoded = plan(scenario, method)
            totals[scenario, method] = values
            if encoded is not None:
                exported = encoded
    return totals, exported


def evaluate(grid, scenarios=SCENARIOS):
    n = len(grid) - 1
    if n < 1 or any(len(row) != n + 1 for row in grid):
        raise ValueError("expected a square grid with two or more rows")
    runs, trees = [], {}
    for x, y in product((0, 1), repeat=2):
        totals, exported = solve_initial(grid, x, y, scenarios)
        runs.append(totals)
        if exported is not None:
            trees[f"{x}{y}"] = exported

    rows = []
    for key in scenarios:
        h, beta, fee = key
        costs = {}
        for method in METHODS:
            values = [run[key, method] for run in runs]
            costs[method] = tuple(map(sum, zip(*values, strict=True)))
        limit = 2 * (n - 1)
        costs["full"] = (limit, limit, 0, 0)
        if costs["free"][0] != min(v[0] for v in costs.values()):
            raise ArithmeticError("optimal cost exceeded a feasible strategy")
        row = {"h": str(h), "beta": beta, "L": fee}
        for method, values in costs.items():
            cost, before, after, resume = values
            if cost != before + beta * after + fee * resume or not (
                0 <= resume <= 1 and 0 <= before <= before + after <= limit
            ):
                raise ArithmeticError("inconsistent cost or measurement counts")
            row[method] = dict(zip(FIELDS, map(str, values), strict=True))
        rows.append(row)
    return {"scenarios": rows, "trees": trees}


if __name__ == "__main__":
    grid = json.loads(Path(sys.argv[1]).read_text())["grid"]
    if len(grid) != 9:
        raise ValueError("ORCHID expects counts zero through eight")
    print(json.dumps(evaluate(grid), sort_keys=True, separators=(",", ":")))
