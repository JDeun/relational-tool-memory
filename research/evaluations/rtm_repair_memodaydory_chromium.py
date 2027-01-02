"""CHROMIUM. Factor the read in coordinates (S0 W, S1 W, W)."""

import json
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)


def pair(s, n, ratio):
    """Each plus vote multiplies the odds by ratio and each minus divides."""
    if abs(s) > n or (s + n) % 2:
        raise ValueError("infeasible votes")
    a, b = ratio ** ((n + s) // 2), ratio ** ((n - s) // 2)
    return Q(a + b, 2 * (1 + ratio) ** n), Q(a - b, a + b)


def aggregate(sums, j):
    x, y, w = sums
    a, u = pair(x, 2, 2)
    b, v = pair(y, 2, 2)
    c, t = pair(w, j, 3)
    return a * b * c, (u * t, v * t, u * v, t), (u, v, t)


def stats(z):
    if len(z) not in (4, 6, 7) or not all(x in SIGNS for x in z):
        raise ValueError("invalid observations")
    return (sum(z[:2]), sum(z[2:4]), sum(z[4:]))


def posterior(z):
    return aggregate(stats(z), len(z) - 4)[:2]


def joint(bits, latent):
    s, u, c, w = bits
    if s * u != c:
        return Q()
    a, b, t = latent
    return (1 + s * w * a) * (1 + u * w * b) * (1 + w * t) / 8


def summarize(n):
    mass = Q()
    hits = [Q()] * 4
    both = Q()
    ties = [0] * 4
    for z in product(SIGNS, repeat=n):
        p, means, latent = aggregate(stats(z), n - 4)
        if n == 4 and any(means[i] for i in (0, 1, 3)):
            raise ArithmeticError("unidentified sign changed")
        bits = tuple(1 if v >= 0 else -1 for v in means)
        mass += p
        both += p * joint(bits, latent)
        for i, m in enumerate(means):
            hits[i] += p * (1 + abs(m)) / 2
            ties[i] += int(not m)
    if mass != 1:
        raise ArithmeticError("mass")
    return {"hit": hits, "joint": both, "ties": ties}


def audit():
    return {
        "rows": [[m, *v] for z in product(SIGNS, repeat=6) for m, v in [posterior(z)]],
        "scores": {
            name: summarize(n) for name, n in (("none", 4), ("before", 6), ("after", 7))
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, default=str, allow_nan=False))
