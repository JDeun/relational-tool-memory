"""TINAMOU. Exact direction and command ceilings when report links can break."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, prod

SIGNS = (-1, 1)
ERRORS = (Q(1, 8), Q(1, 4))
BREAKS = (Q(0), Q(1, 2), Q(1))
SIZES = (1, 3, 5, 9)
TRAIN = Q(25, 32)
HALF = Q(1, 2)


def channel(marker_error, execution_error, broken):
    """Enumerate two raw reports. The common requested sign cancels."""
    for r in SIGNS:
        joint = dict.fromkeys(product(SIGNS, repeat=2), Q(0))
        for h, other, a, b, split in product(SIGNS, SIGNS, SIGNS, SIGNS, (0, 1)):
            pa = marker_error if a < 0 else 1 - marker_error
            pb = execution_error if b < 0 else 1 - execution_error
            w = (broken if split else 1 - broken) * pa * pb / 4
            joint[r * h * a, (other if split else h) * b] += w
        assert sum(joint.values()) == 1
        # Under uniform execution, the product retains all direction information.
        assert all(joint[x, y] == joint[-x, -y] for x, y in joint)
        correct = sum(v for (x, y), v in joint.items() if x * y == r)
        assert 2 * correct - 1 == (1 - broken) * (1 - 2 * marker_error) * (
            1 - 2 * execution_error
        )
    return correct


def posterior(p, n, k):
    pos = p**k * (1 - p) ** (n - k)
    neg = p ** (n - k) * (1 - p) ** k
    return pos / (pos + neg)


def risk(prob, pos, neg):
    """Brier contribution, weighted by joint masses of this sequence and label."""
    return pos * (1 - prob) ** 2 + neg * prob**2


def evaluate(p, n):
    assert n > 0 and n % 2 and HALF <= p < 1
    mass = optimal = majority = calibrated = fixed = excess = single = Q(0)
    denom = 2 * p.denominator**n
    good, bad = p.numerator, p.denominator - p.numerator
    conditional = {}
    for sequence in product(SIGNS, repeat=n):
        k = sequence.count(1)
        pos, neg = (
            Q(prod(good if s == r else bad for s in sequence), denom) for r in (1, -1)
        )
        weight = pos + neg
        mass += weight
        prob = pos / weight
        assert prob == posterior(p, n, k)
        previous = conditional.setdefault(k, prob)
        assert previous == prob
        fitted = posterior(TRAIN, n, k)
        optimal += max(pos, neg)
        majority += pos if 2 * k > n else neg
        calibrated += risk(prob, pos, neg)
        fixed += risk(fitted, pos, neg)
        excess += weight * (prob - fitted) ** 2
        # R=-1 selects left, R=+1 right. Both latent signs are observed exactly.
        for left, right in product(SIGNS, repeat=2):
            positive = neg * (left == 1) + pos * (right == 1)
            single += max(positive, weight - positive) / 4
    assert mass == 1
    assert (
        optimal
        == majority
        == sum(comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))
    )
    assert excess == fixed - calibrated and (excess == 0) == (p == TRAIN)
    assert single == (1 + optimal) / 2
    return {
        "n": n,
        "sequences": 2**n,
        "direction": optimal,
        "majority": majority,
        "posterior_by_positive_count": [conditional[k] for k in range(n + 1)],
        "single": single,
        "pair": single**2,
        "brier": calibrated,
        "train_brier": fixed,
        "excess": excess,
        "single_brier": calibrated / 2,
        "single_train_brier": fixed / 2,
        "single_excess": excess / 2,
    }


def study():
    rows = []
    for a, b, d in product(ERRORS, ERRORS, BREAKS):
        p = channel(a, b, d)
        for n in SIZES:
            rows.append(
                {
                    "marker_error": a,
                    "execution_error": b,
                    "broken": d,
                    "match": p,
                    **evaluate(p, n),
                }
            )
    return {
        "train_match": TRAIN,
        "rows": rows,
        "all_majority_optimal": all(v["direction"] == v["majority"] for v in rows),
        "miscalibrated": sum(v["excess"] > 0 for v in rows),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
