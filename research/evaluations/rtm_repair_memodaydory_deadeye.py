"""DEADEYE. Equal source marginals, unequal XOR-to-OR revisions.

All decisions are based on past counts. The pair of actual bits for the
current event enters only its scoring distribution. Integer weights have
denominator 16 per event, with one further factor 3 for the tool prior.
"""

import json
from fractions import Fraction as F
from itertools import product
from math import comb

WORLDS = (1, 3, 5)
ACTIONS = tuple(product((0, 1), repeat=2))
SIZES = (0, 2, 4, 8, 16, 32, 64)


def masses(z):
    """Output-pair masses, also sufficient for the full paired history."""
    if not 0 <= z <= 6:
        raise ValueError("Joint probability incompatible with marginals")
    return 4 + z, z, 0, 12 - 2 * z


def stats(action, z):
    first = second = joint = 0
    for truth, weight in zip(ACTIONS, masses(z), strict=True):
        first += weight * (truth[0] == action[0])
        second += weight * (truth[1] == action[1])
        joint += weight * (truth == action)
    changed = action[0] != action[1]
    return (first, second, joint, 16 * changed, z * changed, (16 - z) * changed)


FIELDS = ("before", "after", "both", "changes", "neededChanges", "unnecessaryChanges")
VALUES = tuple(tuple(stats(action, z) for z in WORLDS) for action in ACTIONS)


def objective(reward, pair):
    return reward[2] if pair else reward[0] + reward[1]


def choose(weights, pair):
    if len(weights) != 3 or min(weights) < 0 or not sum(weights):
        raise ValueError("Three nonnegative masses, not all zero, required")

    def value(a):
        return sum(
            p * objective(m, pair) for p, m in zip(weights, VALUES[a], strict=True)
        )

    return max(range(4), key=value)


def policy(n, pair):
    """Group the two permutations of a mismatch, each with mass 6-z."""
    if n < 0:
        raise ValueError("Negative sample count")
    full = [[0] * 4 for _ in WORLDS]
    coarse = [[0] * 4 for _ in WORLDS]
    for k in range(n + 1):
        reduced = [comb(n, k) * z**k * (16 - z) ** (n - k) for z in WORLDS]
        action = choose(reduced, pair)
        check = [0] * 3
        for j in range(n - k + 1):
            remaining = n - k - j
            multiplicity = comb(n, k) * comb(n - k, j)
            weights = [
                multiplicity * z**k * (4 + z) ** j * (12 - 2 * z) ** remaining
                for z in WORLDS
            ]
            best = choose(weights, pair)
            for i, x in enumerate(weights):
                full[i][best] += x
                check[i] += x
        if check != reduced:
            raise ArithmeticError("History marginal mismatch")
        for i, x in enumerate(reduced):
            coarse[i][action] += x
    return full, coarse


def expected(weights, n):
    if len(weights) != 3 or any(min(row) < 0 or sum(row) != 16**n for row in weights):
        raise ArithmeticError("Missing or negative mass")
    denominator = 3 * 16 ** (n + 1)
    out = [0] * len(FIELDS)
    for i, row in enumerate(weights):
        for action, count in enumerate(row):
            for k, value in enumerate(VALUES[action][i]):
                out[k] += count * value
    return tuple(F(x, denominator) for x in out)


def describe(reward):
    return {
        **dict(zip(FIELDS, map(float, reward), strict=True)),
        "mean": float((reward[0] + reward[1]) / 2),
    }


def constant(actions):
    return [[int(k == a) for k in range(4)] for a in actions]


def panel(pair):
    fixed = [expected(constant([a] * 3), 0) for a in range(4)]
    best = max(range(4), key=lambda i: objective(fixed[i], pair))
    known = [
        max(range(4), key=lambda a: objective(VALUES[a][i], pair)) for i in range(3)
    ]
    oracle = expected(constant(known), 0)
    product_z = F(9, 4)  # 16 * (3/8)^2
    independent = max(
        range(4), key=lambda a: objective(stats(ACTIONS[a], product_z), pair)
    )
    ceiling = objective(oracle, pair)
    lower = (ceiling - objective(fixed[best], pair)) / (1 if pair else 2)
    rows = {}
    for n in SIZES:
        full, coarse = (expected(w, n) for w in policy(n, pair))
        if not (
            ceiling
            >= objective(full, pair)
            >= objective(coarse, pair)
            >= objective(fixed[best], pair)
        ):
            raise ArithmeticError("Information order violated")
        rows[str(n)] = {
            "paired": describe(full),
            "only11": describe(coarse),
            "strict": objective(full, pair) > objective(coarse, pair),
        }

    def label(a):
        return "".join(str(x) for x in ACTIONS[a])

    return {
        "fixed": {label(i): describe(x) for i, x in enumerate(fixed)},
        "knownActions": list(map(label, known)),
        "known": describe(oracle),
        "bestFixed": label(best),
        "product": label(independent),
        "bestFixedRegret": str(lower),
        "sizes": rows,
    }


def report():
    return {"mean": panel(False), "both": panel(True)}


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
