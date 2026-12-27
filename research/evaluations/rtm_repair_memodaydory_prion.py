"""PRION: global orientation ambiguity and independent labeled anchors.

Couple two fixed worlds by negating u,v,w and both latent b signs. This is a
prior-preserving bijection; all command means are identical pointwise. Adding
the same Gaussian noise to each pair preserves equality, with independent
noise across commands. Share the report randomness too: C, R and O are
unchanged, so even an adaptive observer can use the same history and coins.

Every resulting guess is the same in both worlds and exactly one of the two
opposite labels is correct. Thus the two accuracies sum to one, bounding the
worse by 1/2. A fair independent guess attains 1/2, including on repeated
unlabeled data when the orientation is shared over the whole device group.
"""

import json
from fractions import Fraction as F
from itertools import product
from math import erfc, sqrt

SIGNS = (-1, 1)
A = F(5, 4)
D = F(7, 4)
RHO = F(9, 16)
COUNTS = (1, 2, 4, 8, 16, 32)
LIMIT = 0.001
AXES = (
    (F(3, 5), F(4, 5), F(0)),
    (F(-4, 5), F(3, 5), F(0)),
    (F(0), F(0), F(1)),
)


def world(orientation, signs, o, c, r):
    u, v, w = AXES
    secondary = v if c == 1 else w
    means = tuple(
        tuple(
            orientation * (A * signs[i] * x + D * o * c * signs[1 - i] * y)
            for x, y in zip(u, secondary, strict=True)
        )
        for i in range(2)
    )
    # J and the three direction reports are conditionally independent binary
    # observations. Their means fix the entire joint law conditional on C,R.
    report_means = (RHO * c, RHO * r, RHO * r, RHO * r)
    return (o, means, report_means), signs[int(r == 1)]


def coupled_worlds():
    mass = F(0)
    pair_hits = {-1: F(0), 1: F(0)}
    count = 0
    for signs in product(SIGNS, repeat=2):
        opposite = tuple(-b for b in signs)
        for o, r, c in product(SIGNS, SIGNS, (1, -1, 0)):
            probability = F(2 if c == 1 else 1, 64)
            first, y = world(1, signs, o, c, r)
            second, z = world(-1, opposite, o, c, r)
            assert first == second and y == -z
            # Both possible guesses score exactly once for this coupled pair.
            for guess in SIGNS:
                correct = int(guess == y) + int(guess == z)
                assert correct == 1
                pair_hits[guess] += probability * correct
            mass += probability
            count += 1
    assert mass == 1 and all(value == 1 for value in pair_hits.values())
    return {
        "latent_pairs": count,
        "coupled_mass": mass,
        "accuracy_sum": pair_hits[1],
        "worst_case_bound": pair_hits[1] / 2,
        "fair_guess_accuracy": F(1, 2),
    }


def orientation_error(n):
    """With unsigned unit axis q, b<q,X> is N(±5/4,1).

    For n independent labels the signed projection sum has mean ±nA and
    variance n. Its sign is the equal-prior likelihood ratio decision.
    """
    if n < 0:
        raise ValueError("negative anchor count")
    return erfc(float(A) * sqrt(n / 2)) / 2


def study():
    n = 1
    while orientation_error(n) >= LIMIT:
        n += 1
    assert orientation_error(n) < LIMIT <= orientation_error(n - 1)
    return {
        **coupled_worlds(),
        "anchor_errors": {str(k): orientation_error(k) for k in COUNTS},
        "limit": LIMIT,
        "minimum_n": n,
        "error_at_minimum": orientation_error(n),
        "error_at_previous": orientation_error(n - 1),
        "assumes_exact_unsigned_axis": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
