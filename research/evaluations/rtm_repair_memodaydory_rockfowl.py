"""ROCKFOWL: polarity randomization with correlated offsets and common faults."""

import json
from fractions import Fraction as F
from itertools import product

SIGNS = (-1, 1)
OFFSETS = (F(1, 8), F(-1, 8))
POLARITIES = {
    "fixed": ((1, 1),),
    "together": ((1, 1), (-1, -1)),
    # The offsets have opposite signs, so record both one-sided choices.
    "first_only": ((1, 1), (-1, 1)),
    "second_only": ((1, 1), (1, -1)),
    "independent": tuple(product(SIGNS, repeat=2)),
}
FAULTS = {
    "reversal": ((-1, F(1, 4)), (1, F(3, 4))),
    "dropout": ((0, F(1, 4)), (1, F(3, 4))),
}


def report_means(c, u, k, pair):
    return tuple(
        offset + F(u, 4) + F(s * k * c, 2)
        for offset, s in zip(OFFSETS, pair, strict=True)
    )


def outcomes(c, pairs, faults):
    """Sample the common variables once, then multiply conditional likelihoods."""
    pmf = {-3: F(0), 5: F(0)}
    for pair, u, (k, pk) in product(pairs, SIGNS, faults):
        weight = pk / (2 * len(pairs))
        a, b = report_means(c, u, k, pair)
        assert abs(a) <= 1 and abs(b) <= 1
        for j1, j2 in product(SIGNS, repeat=2):
            value = 1 - 4 * pair[0] * j1 * pair[1] * j2
            pmf[value] += weight * (1 + j1 * a) * (1 + j2 * b) / 4
    assert sum(pmf.values()) == 1
    return pmf


def bias_terms(c, pairs, faults):
    """Independent expansion of E[1-4s1J1s2J2] - (1-C²)."""
    polar_product = F(sum(x * y for x, y in pairs), len(pairs))
    offset = sum(OFFSETS[0] * x + OFFSETS[1] * y for x, y in pairs) / len(pairs)
    k_mean = sum(k * p for k, p in faults)
    k_square = sum(k * k * p for k, p in faults)
    return {
        "shared_offset": -4 * polar_product * (OFFSETS[0] * OFFSETS[1] + F(1, 16)),
        "offset_signal": -2 * c * k_mean * offset,
        "lost_signal": (1 - k_square) * c * c,
    }


def evaluate(c, pairs, faults):
    pmf = outcomes(c, pairs, faults)
    target = int(c == 0)
    mean = sum(y * p for y, p in pmf.items())
    variance = sum((y - mean) ** 2 * p for y, p in pmf.items())
    terms = bias_terms(c, pairs, faults)
    assert mean - target == sum(terms.values())
    assert variance == 16 - (mean - 1) ** 2
    return {
        "target": target,
        "mean": mean,
        "bias": mean - target,
        "variance": variance,
        "bias_terms": terms,
        "pmf": {str(y): p for y, p in pmf.items()},
    }


def study():
    rows = {}
    unbiased = {}
    for fault, law in FAULTS.items():
        rows[fault] = {
            name: {str(c): evaluate(c, pairs, law) for c in (1, -1, 0)}
            for name, pairs in POLARITIES.items()
        }
        unbiased[fault] = [
            name
            for name, cases in rows[fault].items()
            if all(r["bias"] == 0 for r in cases.values())
        ]
    return {"rows": rows, "unbiased_for_all_C": unbiased, "polarities": POLARITIES}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
