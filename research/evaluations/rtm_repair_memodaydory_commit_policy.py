"""Integer-cost stopping plans for a table of observed SQLite outcomes."""

from functools import cache

import numpy as np
from rtm_repair_memodaydory_commit_exact import solve

PRICES = (1, 2, 1, 1, 2)
BUDGET = 3
ARMS = (
    "adaptive",
    "direct",
    "fixed",
    "greedy",
    "immediate",
    "uniform",
    "none",
    "old",
    "hold",
)


def _validate(p, y, w):
    p, y, w = map(np.asarray, (p, y, w))
    if (
        p.ndim != 2
        or not len(p)
        or p.shape[1] != 5
        or y.shape != (len(p), 4)
        or w.shape != (len(p),)
        or p.dtype.kind not in "biu"
        or y.dtype.kind not in "biu"
        or w.dtype.kind not in "iu"
        or not (np.isin(p, [0, 1]).all() and np.isin(y, [0, 1]).all() and (w > 0).all())
    ):
        raise ValueError("Expected binary responses, labels and positive masses")
    return p.tolist(), y.tolist(), w.tolist()


def plan(p, y, w, kind="adaptive"):
    """Return a tree, the training loss and the training price in integer units."""
    if kind not in ("adaptive", "greedy", "immediate", "none"):
        raise ValueError("Unknown stopping rule")
    probes, answers, weights = _validate(p, y, w)

    @cache
    def leaf(rows):
        mass = sum(weights[i] for i in rows)
        loss = 0
        decisions = []
        for k in range(4):
            pos = sum(weights[i] for i in rows if answers[i][k])
            action = 0 if 4 * pos < mass else 1 if 4 * pos > 3 * mass else -1
            loss += 4 * mass if action < 0 else 16 * (pos if not action else mass - pos)
            decisions.append(action)
        return loss, 0, (-1, tuple(decisions))

    def branch(j, rows, left, right):
        charge = PRICES[j] * sum(weights[i] for i in rows)
        return (
            charge + left[0] + right[0],
            charge + left[1] + right[1],
            (j, left[2], right[2]),
        )

    @cache
    def decision(rows, available, budget):
        best = leaf(rows)
        if not rows or not budget:
            return best
        split = {}
        for j in available:
            if PRICES[j] > budget:
                continue
            rest = tuple(i for i in available if i != j)
            a, b = (tuple(i for i in rows if probes[i][j] == s) for s in (0, 1))
            split[j] = a, b, rest
            if kind == "greedy":
                trial = branch(j, rows, leaf(a), leaf(b))
            else:
                trial = branch(
                    j,
                    rows,
                    decision(a, rest, budget - PRICES[j]),
                    decision(b, rest, budget - PRICES[j]),
                )
            best = min(best, trial)
        j = best[2][0]
        if kind == "greedy" and j != -1:
            a, b, rest = split[j]
            return branch(
                j,
                rows,
                decision(a, rest, budget - PRICES[j]),
                decision(b, rest, budget - PRICES[j]),
            )
        return best

    available = (
        () if kind == "none" else (0, 2, 3) if kind == "immediate" else tuple(range(5))
    )
    loss, units, tree = decision(tuple(range(len(weights))), available, BUDGET)
    return tree, loss, units


def policies(probes, labels, w, old):
    adaptive = plan(probes, labels, w)
    direct = solve(probes, labels, w, "adaptive")
    if direct != adaptive:
        raise ArithmeticError("Direct and adaptive plan disagree")
    return (
        adaptive[0],
        direct[0],
        solve(probes, labels, w, "fixed")[0],
        plan(probes, labels, w, "greedy")[0],
        plan(probes, labels, w, "immediate")[0],
        plan(probes, labels, [1] * len(w))[0],
        plan(probes, labels, w, "none")[0],
        (-1, tuple(map(int, old))),
        (-1, (-1,) * 4),
    )


def execute(tree, observe):
    """An observer receives just the next probe id. No profiles or target reads."""
    trace = []
    charged = 0
    while tree[0] != -1:
        j = tree[0]
        if (
            type(j) is not int
            or not 0 <= j < len(PRICES)
            or any(k == j for k, _ in trace)
            or charged + PRICES[j] > BUDGET
        ):
            raise ValueError("Invalid, repeated or over-budget probe")
        charged += PRICES[j]
        bit = observe(j)
        if bit not in (0, 1):
            raise ValueError("Expected one response bit")
        trace.append((j, int(bit)))
        tree = tree[1 + int(bit)]
    if len(tree) != 2 or len(tree[1]) != 4 or any(v not in (-1, 0, 1) for v in tree[1]):
        raise ValueError("Bad leaf")
    return tuple(tree[1]), trace, charged
