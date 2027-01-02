"""R6964. Freeze clustered audit likelihoods and affine decision functions."""

from itertools import combinations_with_replacement
from math import comb, factorial

import numpy as np
import rtm_repair_probequality_policy as base

io, PINS = base.io, base.PINS
REG = "05279e38d39d02073e7cddfb2102d5bfd6764854"
SIZES = (1, 2, 4, 8, 16, 32, 64)
WORLDS = ("A", "B", "D", "E")
RULES = ("independent", "shared")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-probegroups-{label}.json"


DEST = file(6964, "policy")


def distribution(g):
    if g not in SIZES:
        raise ValueError("Group size must divide the 64-probe budget")

    def binomial(p):
        return np.array([comb(g, j) * p**j * (1 - p) ** (g - j) for j in range(g + 1)])

    a = (binomial(0.0) + binomial(4 / 7)) / 2
    b = (binomial(6 / 35) + binomial(2 / 5)) / 2
    d = 0.4 * a
    d[[0, -1]] += 0.6 * np.array([5 / 7, 2 / 7])
    if g == 1:
        # Singletons are identical even though their float evaluations differ.
        b = a.copy()
        d = a.copy()
    return np.stack([a, b, d, (b + d) / 2])


def histories(g):
    likelihood = distribution(g)
    m = 64 // g
    rows = np.stack(
        [
            np.bincount(x, minlength=g + 1)
            for x in combinations_with_replacement(range(g + 1), m)
        ]
    )
    multiplicity = []
    for row in rows:
        count = factorial(m)
        for k in row[row > 1]:
            count //= factorial(int(k))
        multiplicity.append(count)
    mass = (likelihood[None, :, :] ** rows[:, None, :]).prod(-1) * np.array(
        multiplicity, dtype=float
    )[:, None]
    np.testing.assert_allclose(mass.sum(0), 1, atol=1e-13, rtol=0)
    if (mass <= 0).any():
        raise ValueError("Missing histogram")
    return np.pad(rows, ((0, 0), (0, 64 - g))), mass


def infer(mass):
    # Training prior has no E term. The two rules differ in their
    # assumptions about access to records with shared delivery errors.
    a, b, d = mass[:, :3].T
    weak = (b + d) / 2
    return np.stack([b / (a + b), weak / (a + weak)], axis=1)


def endpoints(effects):
    bits, route = base.readers()
    d = base.age.flip.read.layer.rows(64)[:, 0]
    return np.stack(
        [
            base.age.expected_sign(bits, route, d, (1 - effect) / 2)
            for effect in effects[:2]
        ],
        axis=2,
    )


def report():
    law = io.load(base.src.DEST, PINS[6960])
    panels = [histories(g) for g in SIZES]
    size = np.concatenate(
        [
            np.full(len(x), g, dtype=np.int64)
            for g, (x, _) in zip(SIZES, panels, strict=True)
        ]
    )
    counts, mass = (np.concatenate(a) for a in zip(*panels, strict=True))
    ends = endpoints(law["effect"])
    np.testing.assert_array_equal(counts.sum(1) * size, 64)
    return {
        "run": 6964,
        "registration": REG,
        "sources": [PINS[n] for n in (6951, 6954, 6960)],
        "methods": base.age.METHODS,
        "rules": RULES,
        "worlds": WORLDS,
        "sizes": SIZES,
        "layout": "One row per histogram with count of groups by number of negative responses. Mass by A,B,D,E. Post is P(not A) under A:B=1:1 or A:B:D=2:1:1. Score is first endpoint + post times the endpoint difference; absolute value <=1e-12 ties. Last axes A,B and flat R6949 rows.",
    }, {"size": size, "counts": counts, "mass": mass, "post": infer(mass), "ends": ends}


if __name__ == "__main__":
    io.save(DEST, *report())
