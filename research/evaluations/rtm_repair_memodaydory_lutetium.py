"""LUTETIUM. Retaining a randomized challenge when both channels respond."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb

SIGNS = (-1, 1)
LIMITS = (0, 1, 2, 3, 4, 8, 16, 32)
MODES = ("lost", "retained", "anchor", "known", "varying", "exchangeable")


def rank(n, k, key):
    if key == "known":
        return k
    if key in ("retained", "anchor"):
        return abs(2 * k - n + int(key == "anchor"))
    return 0


def likelihood(n, k, key):
    if key == "known":
        return 4**k
    if key in ("retained", "anchor"):
        return (4 if key == "anchor" else 1) * 4**k + 4 ** (n - k)
    return 1


def raw(key, w):
    # The second column is independent, even when it changes with every request.
    # For the exchangeable counterexample both have fresh, independent errors.
    out = {(a, b): Q() for a, b in product(SIGNS, repeat=2)}
    for c, e, f in product(SIGNS, repeat=3):
        x = c * w * e
        y = c * w * f if key == "exchangeable" else f
        if key != "lost":
            x, y = x * c, y * c
        mass = Q(4 if e == 1 else 1, 5) / 2
        mass *= Q(4 if f == 1 else 1, 5) if key == "exchangeable" else Q(1, 2)
        out[x, y] += mass
    return out


def conditional(n, k, key, w):
    if key == "known":
        return int(w == 1) * 4**k
    if key in ("lost", "varying"):
        return 1
    weight = 4 if key == "anchor" and w == 1 else 1
    return weight * 4 ** (k if w == 1 else n - k)


def evaluate(n, key):
    # Sign-normalize by the observed anchor or the revealed instrument where available.
    total = wrong = tied = optimal = 0
    for a, b in product(range(n + 1), repeat=2):
        ways = comb(n, a) * comb(n, b)

        def joint(i, j):
            return sum(
                conditional(n, i, key, w)
                * (conditional(n, j, key, w) if key == "exchangeable" else 1)
                for w in SIGNS
            )

        l, r = joint(a, b), joint(b, a)
        u, v = rank(n, a, key), rank(n, b, key)
        if (l > r, l == r) != (u > v, u == v):
            raise ArithmeticError("rank differs from latent enumeration")
        if key != "exchangeable" and l * likelihood(n, b, key) != r * likelihood(
            n, a, key
        ):
            raise ArithmeticError("likelihood ratio")
        total += ways * (l + r)
        wrong += ways * (r if u >= v else l)
        tied += ways * (l + r) * (u == v)
        optimal += ways * min(l, r)
    if wrong != optimal:
        raise ArithmeticError("nonoptimal")
    err = Q(wrong, total)
    return {
        "error": err,
        "ties": Q(tied, total),
        "loss": err + Q(n + int(key == "anchor"), 64),
    }


def audit():
    for w in SIGNS:
        if set(raw("lost", w).values()) != {Q(1, 4)}:
            raise ArithmeticError("lost control not uniform")
        table = raw("exchangeable", w)
        if table[1, -1] != table[-1, 1]:
            raise ArithmeticError("swapped positions")
    if any(
        raw("retained", 1)[v] + raw("retained", -1)[v] != Q(1, 2)
        for v in product(SIGNS, repeat=2)
    ):
        raise ArithmeticError("fresh orientation")
    return [
        {"n": n, "methods": {key: evaluate(n, key) for key in MODES}} for n in LIMITS
    ]


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, default=str, allow_nan=False))
