"""FOSSA. Minimum information and work for a bounded set of future edits."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import permutations, product
from math import prod

SIGNS = (-1, 1)
EVENTS = tuple(product(SIGNS, repeat=4))
ORDERS = tuple(permutations(range(4)))


def weights(obs):
    def likelihood(a, b, s):
        senses = (5 * a + 2 * s, 4 * b - 3 * s, 5 * a * b + s, 6 * s)
        return prod(8 + y * r for y, r in zip(obs, senses, strict=True))

    return tuple(
        sum(likelihood(a, b, s) for s in SIGNS) for a, b in product(SIGNS, repeat=2)
    )


def requests(obs, radius):
    return [
        o for o in EVENTS if sum(x != y for x, y in zip(obs, o, strict=True)) <= radius
    ]


def responses(obs, radius, exact):
    rows = [weights(y) for y in requests(obs, radius)]

    def code(w, e):
        dot = sum(x * y for x, y in zip(w, e, strict=True))
        return dot if exact else int(dot > 0)

    # Each column denominator is known from the requested observation.
    return tuple(tuple(code(w, e) for w in rows) for e in EVENTS)


def solve(labels, order=None):
    @cache
    def cost(ids, remaining):
        first = labels[ids[0]]
        if all(labels[i] == first for i in ids):
            return 0, (None, first)
        best = None
        for j in remaining if order is None else remaining[:1]:
            tail = tuple(x for x in remaining if x != j)
            neg, pos = (tuple(i for i in ids if EVENTS[i][j] == s) for s in SIGNS)
            a, l = cost(neg, tail)
            b, r = cost(pos, tail)
            reads = len(ids) + a + b
            if best is None or reads < best[0]:
                best = reads, (j, l, r)
        if best is None:
            raise ArithmeticError("inconsistent completion")
        return best

    spent, tree = cost(tuple(range(16)), order if order is not None else ORDERS[0])
    replay = 0
    for bits, truth in zip(EVENTS, labels, strict=True):
        node = tree
        seen = set()
        while node[0] is not None:
            j = node[0]
            if j in seen:
                raise ArithmeticError("repeated read")
            seen.add(j)
            node = node[1 if bits[j] < 0 else 2]
        if node[1] != truth:
            raise ArithmeticError("incorrect exit")
        replay += len(seen)
    if spent != replay:
        raise ArithmeticError("cost mismatch")
    return Q(spent, 16)


def inspect(obs, radius, exact):
    labels = responses(obs, radius, exact)
    count = len(set(labels))
    fixed = [solve(labels, order) for order in ORDERS]
    adaptive = solve(labels)
    if adaptive > min(fixed):
        raise ArithmeticError("restricted order outperformed optimum")
    return {
        "mass": Q(sum(weights(obs)), 8 * 16**4),
        "classes": count,
        "bits": (count - 1).bit_length(),
        "given": fixed[0],
        "fixed": min(fixed),
        "order": ORDERS[fixed.index(min(fixed))],
        "adaptive": adaptive,
    }


def analyze(radius, exact):
    rows = [inspect(obs, radius, exact) for obs in EVENTS]
    if sum(t["mass"] for t in rows) != 1:
        raise ArithmeticError("not normalized")
    return {
        "rows": rows,
        "max_bits": max(t["bits"] for t in rows),
        "min_bits": min(t["bits"] for t in rows),
        "mean": {
            k: sum(t["mass"] * t[k] for t in rows)
            for k in ("given", "fixed", "adaptive", "bits")
        },
    }


if __name__ == "__main__":
    out = {
        name: {str(r): analyze(r, exact) for r in (0, 1, 2, 4)}
        for name, exact in [("answer", False), ("score", True)]
    }
    print(json.dumps(out, sort_keys=True, default=str, separators=(",", ":")))
