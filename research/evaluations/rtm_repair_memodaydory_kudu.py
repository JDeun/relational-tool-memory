"""KUDU. Allocate observations to calibrate a tool without answer labels."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

STATES = tuple(product((-3, -1, 1, 3), (1, 3)))
BUDGET = 8
UNIT = 2048
DEN = 32
PRIOR = (1,) * 8


def child(weights, last, action, sign):
    # Every read consumes a factor of 32 in the common probability denominator.
    if action == "X":
        return tuple(
            w * (16 + sign * r * b) for w, (r, b) in zip(weights, STATES, strict=True)
        )
    if action != "Y" or last not in (-1, 1):
        raise ValueError("second read requires a fresh report")
    updated = []
    for w, (r, b) in zip(weights, STATES, strict=True):
        prior, rem = divmod(w, 16 + last * r * b)
        if rem:
            raise ArithmeticError("missing first likelihood")
        joint = 16 + (last + sign) * r * b + last * sign * b * b
        updated.append(prior * 16 * joint)
    return tuple(updated)


def stop(w):
    total = sum(w)
    signal = sum(v * r for v, (r, _) in zip(w, STATES, strict=True))
    votes = (6 * total, 4 * total + signal, 4 * total - signal)
    choice = votes.index(max(votes))
    return votes[choice] * (UNIT // 8), (0, 1, -1)[choice]


def plan(cost, method, budget=BUDGET, order=""):
    if method not in ("free", "single", "pairs", "fixed", "one", "none"):
        raise ValueError("unknown scheme")
    if method == "fixed" and (
        len(order) > budget or order.replace("XY", "").strip("X")
    ):
        raise ValueError("invalid schedule")

    @cache
    def visit(w, last, left):
        decision, leaf = stop(w)
        best = decision * DEN**left
        if not left or method == "none":
            return best, leaf
        mandatory = False
        if method == "pairs":
            mandatory = last != 0
            actions = "Y" if mandatory else ("X" if left >= 2 else "")
        elif method == "fixed":
            actions = order[budget - left : budget - left + 1]
            mandatory = bool(actions)
        else:
            actions = "XY" if last and method != "single" else "X"
        price = cost * sum(w) * DEN**left
        selected = None
        for arm in actions:
            children = tuple(
                (child(w, last, arm, s), s if arm == "X" else 0) for s in (-1, 1)
            )
            if method == "one":
                now = sum(stop(u)[0] * DEN ** (left - 1) for u, _ in children) - price
                if now > best:
                    best = now
                    selected = (arm, children)
            else:
                (a, neg), (b, pos) = (visit(u, h, left - 1) for u, h in children)
                if mandatory or a + b - price > best:
                    best = a + b - price
                    leaf = (arm, neg, pos)
        if selected is not None:
            arm, children = selected
            (a, neg), (b, pos) = (visit(u, h, left - 1) for u, h in children)
            return a + b - price, (arm, neg, pos)
        return best, leaf

    worth, tree = visit(PRIOR, 0, budget)
    visit.cache_clear()
    return Q(worth, UNIT * len(STATES) * DEN**budget), tree


def fixed(cost, budget):
    choices = []
    for n in range(budget + 1):
        for pairs in range(n // 2 + 1):
            order = "XY" * pairs + "X" * (n - 2 * pairs)
            net, tree = plan(cost, "fixed", budget, order)
            choices.append((net, tree, order))
    return max(choices, key=lambda x: x[0])


def menu(cost, budget=BUDGET):
    out = {}
    for name in ("free", "single", "pairs", "one", "none"):
        net, tree = plan(cost, name, budget)
        out[name] = {"net": str(net), "tree": tree}
    net, tree, order = fixed(cost, budget)
    out["fixed"] = {"net": str(net), "tree": tree, "order": order}
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            {"plans": {str(k): menu(k) for k in (0, 1, 4, 16)}},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
