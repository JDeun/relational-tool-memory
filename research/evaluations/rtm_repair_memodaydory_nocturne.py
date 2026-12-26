"""NOCTURNE. Value of calibration across a changing sequence of causes."""

import json
from fractions import Fraction as Q
from functools import cache
from typing import NamedTuple

HORIZON = 8
USES = (1, 16, 64, 256)
POLICIES = ("future", "myopic", "diagnosis", "always", "never")


class Node(NamedTuple):
    mass: int
    skip: Q
    inspect: Q
    map_skip: int
    map_inspect: int
    children: tuple


def tree(h, value, horizon=HORIZON):
    """Integer U,D path weights. Each observation scales by 50, even a skip.

    Pad each time's weights to the final common denominator. Thus child
    values already include reach probabilities and can simply be added.
    Only the posterior of the calibration observation carries forward.
    """
    h = Q(h)
    if not 0 <= h <= 1 or horizon < 1:
        raise ValueError("invalid hazard or horizon")
    flip = h.numerator
    stay = h.denominator - flip
    nodes = [None]  # terminal continuation

    def weighted(u, d):
        return (u + d) * value(Q(u, u + d))

    @cache
    def visit(left, u, d):
        if not left:
            return 0
        skip = (50 * u, 50 * d)
        match = (49 * u, 37 * d)
        mismatch = (u, 13 * d)
        children = tuple(
            visit(left - 1, stay * a + flip * b, flip * a + stay * b)
            for a, b in (skip, match, mismatch)
        )
        pad = (50 * h.denominator) ** (left - 1)
        node = Node(
            sum(skip) * pad,
            weighted(*skip) * pad,
            (weighted(*match) + weighted(*mismatch)) * pad,
            max(skip) * pad,
            (max(match) + max(mismatch)) * pad,
            children,
        )
        if node.inspect < node.skip or node.map_inspect < node.map_skip:
            raise ArithmeticError("a free observation can always be ignored")
        if left > 1:
            s, y, n = (nodes[k].mass for k in children)
            if s != y + n or s != node.mass:
                raise ArithmeticError("probability leakage")
        nodes.append(node)
        return len(nodes) - 1

    visit(horizon, 1, 1)
    return nodes


class Totals(NamedTuple):
    net: Q
    correct: int
    checks: int
    buy_negative: int
    defer_positive: int
    first_step: int | None


def decide(node, skip, match, mismatch, policy, fee):
    charge = fee * node.mass
    immediate = node.inspect - charge
    net_skip = node.skip + skip.net
    net_inspect = immediate + match.net + mismatch.net
    correct = node.map_inspect + match.correct + mismatch.correct
    checks = node.mass + match.checks + mismatch.checks
    if policy == "future":
        buy = net_inspect > net_skip
    elif policy == "myopic":
        buy = immediate > node.skip
    elif policy == "diagnosis":
        # Optimize cumulative MAP accuracy minus the same calibration cost.
        gain = correct - node.map_skip - skip.correct
        buy = gain > fee * (checks - skip.checks)
    else:
        buy = policy == "always"
    if buy:
        return Totals(
            net_inspect,
            correct,
            checks,
            match.buy_negative
            + mismatch.buy_negative
            + node.mass * (immediate < node.skip),
            match.defer_positive + mismatch.defer_positive,
            1,
        )
    return Totals(
        net_skip,
        node.map_skip + skip.correct,
        skip.checks,
        skip.buy_negative,
        skip.defer_positive + node.mass * (immediate > node.skip),
        skip.first_step + 1 if skip.first_step else None,
    )


def evaluate(nodes, uses, horizon=HORIZON):
    fee = Q(1, 128 * uses)
    root = nodes[-1].mass
    policies = {}
    for policy in POLICIES:
        values = [Totals(Q(0), 0, 0, 0, 0, None)]
        for node in nodes[1:]:
            s, y, n = node.children
            values.append(decide(node, values[s], values[y], values[n], policy, fee))
        r = values[-1]
        policies[policy] = {
            "first": r.first_step == 1,
            "first_step": r.first_step,
            "checks": Q(r.checks, root),
            "F_net": r.net / (root * horizon),
            "cause_accuracy": Q(r.correct, root * horizon),
            "diagnosis_net": (r.correct - fee * r.checks) / (root * horizon),
            "buy_negative": Q(r.buy_negative, root),
            "defer_positive": Q(r.defer_positive, root),
        }
    for method, target in (("future", "F_net"), ("diagnosis", "diagnosis_net")):
        if any(row[target] > policies[method][target] for row in policies.values()):
            raise ArithmeticError("inconsistent Bellman optimum")
    return policies


def study():
    import rtm_repair_memodaydory_zenith as z

    book = z.compile_book()

    @cache
    def value(belief):
        return book.evaluate(belief)[3]

    rows = []
    for h in z.RATES:
        nodes = tree(h, value)
        for n in USES:
            rows.append({"h": str(h), "N": n, "policies": evaluate(nodes, n)})
    return {
        "study": "NOCTURNE",
        "horizon": HORIZON,
        "rows": rows,
        "units": "First is the initial choice. First_step is one-based, null if never. Checks, buy_negative and defer_positive are expected visit counts over the horizon. Strict signs refer to immediate F gain after calibration cost. Accuracy and nets are time averages. Each net charges 1/(128*N) per calibration.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=float, sort_keys=True))
