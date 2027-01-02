"""Exhaustive integer reference for priced tests and per-target abstention."""

from functools import lru_cache
from itertools import permutations, product
from numbers import Integral

PRICES = (1, 2, 1, 1, 2)
BUDGET = 3


def _trees(available, budget):
    # () is a stop, not a fitted leaf. Include both branches independently,
    # even when one will turn out to have no observations.
    yield ()
    for j in available:
        if PRICES[j] <= budget:
            rest = tuple(i for i in available if i != j)
            children = tuple(_trees(rest, budget - PRICES[j]))
            for left, right in product(children, repeat=2):
                yield j, left, right


def _fixed():
    for length in range(BUDGET + 1):
        for order in permutations(range(5), length):
            if sum(PRICES[j] for j in order) <= BUDGET:
                tree = ()
                for j in reversed(order):
                    tree = j, tree, tree
                yield tree


@lru_cache(maxsize=3)
def _shapes(method):
    # Cache only the full list of structural candidates, never optimal values
    # or learned decisions for subproblems.
    if method == "adaptive":
        return tuple(_trees(tuple(range(5)), BUDGET))
    if method == "fixed":
        return tuple(_fixed())
    if method == "none":
        return ((),)
    raise ValueError("Expected adaptive, fixed or none")


def tree_count(method):
    """Count feasible stopping structures before assigning terminal answers."""
    return len(_shapes(method))


def _sequence(x):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if isinstance(x, (tuple, list)):
        return x
    raise ValueError("Expected rows or weights")


def _integer(x, *, binary):
    if hasattr(x, "tolist"):
        x = x.tolist()
    if binary and (not isinstance(x, Integral) or x not in (0, 1)):
        raise ValueError("Expected binary rows")
    if not binary and (not isinstance(x, Integral) or isinstance(x, bool) or x <= 0):
        raise ValueError("Expected positive integer weights")
    return int(x)


def _row(x, width):
    row = _sequence(x)
    if len(row) != width:
        raise ValueError(f"Expected a row of width {width}")
    return tuple(_integer(bit, binary=True) for bit in row)


def _evaluate(shape, rows):
    """Evaluate this entire specified tree, with no local choice to stop."""
    total = sum(w for _, _, w in rows)
    if not shape:
        decisions = []
        loss = 0
        for col in range(4):
            positive = sum(w for _, y, w in rows if y[col])
            # Sorting (cost, answer) places hold (-1) before 0 and 1,
            # including the zero-mass case.
            cost, answer = min(
                (4 * total, -1), (16 * positive, 0), (16 * (total - positive), 1)
            )
            decisions.append(answer)
            loss += cost
        return loss, 0, (-1, tuple(decisions))

    index, left, right = shape
    branches = ([], [])
    for row in rows:
        branches[row[0][index]].append(row)
    loss0, units0, tree0 = _evaluate(left, branches[0])
    loss1, units1, tree1 = _evaluate(right, branches[1])
    paid = PRICES[index] * total
    return loss0 + loss1 + paid, units0 + units1 + paid, (index, tree0, tree1)


def solve(probes, labels, weights, method):
    """Return (tree, weighted loss including probes, weighted probe units).

    Compare every complete feasible structure by loss, then probe units,
    then the fitted tuple itself. All arithmetic uses Python integers.
    """
    shapes = _shapes(method)
    probes, labels, weights = map(_sequence, (probes, labels, weights))
    if not probes or len(probes) != len(labels) or len(probes) != len(weights):
        raise ValueError("Expected aligned, nonempty rows")
    rows = [
        (_row(p, 5), _row(y, 4), _integer(w, binary=False))
        for p, y, w in zip(probes, labels, weights, strict=True)
    ]
    loss, units, tree = min(_evaluate(shape, rows) for shape in shapes)
    return tree, loss, units
