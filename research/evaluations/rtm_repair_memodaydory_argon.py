"""ARGON. Exhaust contingent control trees with exact leaf classification risks."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from typing import NamedTuple

PRICES = (Q(1, 256), Q(1, 64), Q(1, 32), Q(1, 8))
FEES = {"ordinary": 1, "fresh": 3}
RATES = (Q(1, 8), Q(1, 4), Q(1, 32))
BITS = (0, 1)


class Risk(NamedTuple):
    units: Q
    error: Q


def chance(bit, truth, noise):
    return noise if bit != truth else 1 - noise


def path_likelihood(path, world, copy):
    """The first ordinary request initializes the copy, even after a fresh request."""
    first = None
    mass = Q(1)
    for action, bit in path:
        if action == "ordinary":
            if first is None:
                first = bit
            elif copy:
                if bit != first:
                    return Q(0)
                continue
        elif action != "fresh":
            raise ValueError("unknown control")
        mass *= chance(bit, 1 - world, RATES[0])
    return mass


def cues(bits, world, need):
    truth = need ^ world
    return (
        chance(bits[0], truth, RATES[0])
        * chance(bits[1], truth, RATES[1])
        * chance(bits[2], 1 - truth, RATES[2])
    )


def leaf(path):
    """Unnormalized path probability and error mass of the best future actions."""
    weights = [sum(path_likelihood(path, w, d) for d in BITS) / 4 for w in BITS]
    error = Q(0)
    total = Q(0)
    for bits in product(BITS, repeat=3):
        joint = [sum(weights[w] * cues(bits, w, n) for w in BITS) / 2 for n in BITS]
        error += min(joint)
        total += sum(joint)
    if total != sum(weights):
        raise ArithmeticError("lost evaluation mass")
    return total, error


def paths(depth):
    for size in range(depth + 1):
        yield from product(tuple(product(FEES, BITS)), repeat=size)


def trees(table, depth, path=()):
    """Pair every left subtree with every right subtree. Never locally prune."""
    mass, error = table[path]
    yield Risk(Q(0), error)
    if len(path) == depth:
        return
    for action, fee in FEES.items():
        left, right = [path + ((action, bit),) for bit in BITS]
        if table[left][0] + table[right][0] != mass:
            raise ArithmeticError("lost control mass")
        for a, b in product(trees(table, depth, left), trees(table, depth, right)):
            yield Risk(fee * mass + a.units + b.units, a.error + b.error)


def frontier(counts):
    best = None
    for risk in sorted(counts):
        if best is None or risk.error < best:
            yield risk
            best = risk.error


def lower(counts, price):
    losses = {r: r.error + price * r.units for r in counts}
    value = min(losses.values())
    ties = sorted(r for r in counts if losses[r] == value)
    return {
        "loss": value,
        "plans": sum(counts[r] for r in ties),
        "points": [p._asdict() for p in ties],
    }


def study():
    depth = 3
    table = {path: leaf(path) for path in paths(depth)}
    counts = Counter(trees(table, depth))
    if sum(counts.values()) != 723:
        raise ArithmeticError("incomplete depth-three enumeration")
    return {
        "paths": len(table),
        "plans": sum(counts.values()),
        "points": len(counts),
        "frontier": [dict(p._asdict(), plans=counts[p]) for p in frontier(counts)],
        "lower": {str(c): lower(counts, c) for c in PRICES},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
