"""MANGANESE. Enumerate the 32 latent worlds for each observable count record."""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb

SIGNS = (-1, 1)
TRUTHS = tuple(product(SIGNS, repeat=3))


def count_mass(count, plus, probability):
    """Mass of a count, summing all orderings of the underlying events."""
    return comb(count, plus) * probability**plus * (1 - probability) ** (count - plus)


def world_mass(key, h, d, s0, s1, w):
    """Joint probability of a single latent assignment and the observed counts."""
    nplus, pcount, pplus, ccount, cplus, xsum, y, j = key
    # D, S0 and W are independently fair. S1 depends on H and S0.
    prior = F(2 + h, 4) * F(1, 8) * F(4 + 3 * h * s0 * s1, 8)
    history = (
        count_mass(4, nplus, F(2 + h * d, 4))
        * count_mass(pcount, pplus, F(2 + h, 4))
        * count_mass(ccount, cplus, F(3 + 2 * d, 6))
    )
    target = (
        count_mass(2, (xsum + 2) // 2, F(2 + s0 * w, 4))
        * F(4 + 3 * y * s1 * w * d, 8)
        * F(4 + 3 * j * w, 8)
    )
    return prior * history * target


def joint_masses(key):
    """Keep the observation mass in each cell, without posterior normalization."""
    return [
        sum(world_mass(key, h, d, *truth) for h, d in product(SIGNS, repeat=2))
        for truth in TRUTHS
    ]


def keys():
    for nplus in range(5):
        for pcount in range(3):
            for pplus in range(pcount + 1):
                for ccount in range(3 - pcount):
                    for cplus in range(ccount + 1):
                        for xsum, y, j in product((-2, 0, 2), SIGNS, SIGNS):
                            yield [nplus, pcount, pplus, ccount, cplus, xsum, y, j]


def run():
    totals = defaultdict(F)
    rows = []
    for key in keys():
        joint = joint_masses(key)
        mass = sum(joint)
        totals[key[1], key[3]] += mass
        rows.append({"key": key, "mass": str(mass), "joint": list(map(str, joint))})
    if len(totals) != 6 or any(total != 1 for total in totals.values()):
        raise ArithmeticError("invalid probability mass for a fixed allocation")
    return rows


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
