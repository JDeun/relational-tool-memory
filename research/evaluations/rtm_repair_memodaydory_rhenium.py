"""RHENIUM. Enumerate latent tool families and a common instrument exactly."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod

SIGNS = (-1, 1)
WORLDS = tuple(product(SIGNS, repeat=3))
SOURCES = (0, 0, 1, 1, 2, 2, 2)


def targets(world):
    s0, s1, w = world
    return s0, s1, s0 * s1, w


def raw(world, source):
    """P(measured 00, measured 01 | S0, S1, W, source). Source 2 is J."""
    if source not in (0, 1, 2):
        raise ValueError("source")
    table = {pair: Q() for pair in product(SIGNS, repeat=2)}
    for u, c, e, f in product(SIGNS, repeat=4):
        pc = int(c == 1) if source == 2 else Q(5 if c == world[source] else 1, 6)
        pe = Q(7 if e == 1 else 1, 8)
        pf = Q(5 if f == 1 else 1, 6)
        table[u * e, u * c * world[2] * f] += pc * pe * pf / 2
    return table


@cache
def emission(world, source):
    p = raw(world, source)
    masses = tuple(sum(v for (x, y), v in p.items() if x * y == z) for z in SIGNS)
    # The discarded sign must be fair conditional on the product in every world.
    if sum(masses) != 1 or any(2 * v != masses[int(x == y)] for (x, y), v in p.items()):
        raise ArithmeticError("insufficient product")
    return masses


def worlds(z):
    if len(z) not in (4, 6, 7) or any(v not in SIGNS for v in z):
        raise ValueError("invalid sign history")
    for world in WORLDS:
        yield (
            world,
            Q(1, 8)
            * prod(emission(world, SOURCES[i])[int(v > 0)] for i, v in enumerate(z)),
        )


def posterior(z):
    rows = tuple(worlds(z))
    mass = sum(p for _, p in rows)
    return mass, tuple(sum(targets(w)[q] * p for w, p in rows) / mass for q in range(4))


def score(n):
    mass = joint = Q()
    hits = [Q() for _ in range(4)]
    for z in product(SIGNS, repeat=n):
        weight, means = posterior(z)
        mass += weight
        prediction = tuple(1 if x >= 0 else -1 for x in means)
        for world, p in worlds(z):
            actual = targets(world)
            joint += p * (prediction == actual)
            for q in range(4):
                hits[q] += p * (prediction[q] == actual[q])
    if mass != 1:
        raise ArithmeticError("population mass")
    return {"hit": hits, "joint": joint, "mean": sum(hits) / 4}


def study():
    rows = []
    for z in product(SIGNS, repeat=6):
        mass, means = posterior(z)
        rows.append([mass, *means])
    return {
        "rows": rows,
        "scores": {k: score(n) for k, n in (("none", 4), ("before", 6), ("after", 7))},
        "product_sufficient": True,
        "pair_laws_checked": 3 * len(WORLDS),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False, default=str))
