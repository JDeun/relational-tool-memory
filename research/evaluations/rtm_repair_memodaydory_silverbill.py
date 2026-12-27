"""SILVERBILL: what calibration cannot learn about an absent relation.

Compare exact joint mixtures over controls, reports and noiseless locations.
Equal mixtures imply identical calibration laws after adding the same noise,
even beyond Gaussian noise. For a concrete post-shift discrimination example
we choose independent Gaussian noise with the specified covariance.
"""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

SIGNS = (-1, 1)
U = (F(1), F(0))
V = (F(3, 5), F(4, 5))
W = (F(-4, 5), F(3, 5))
A = F(7, 5)
RHO = F(1, 2)
AMPLITUDES = (F(8, 5), F(9, 5))
COV = ((F(1), F(1, 4)), (F(1, 4), F(3, 4)))
PRIORS = {"inactive": (F(0), F(0), F(1)), "positive_only": (F(3, 5), F(0), F(2, 5))}


def negate(x):
    return tuple(-z for z in x)


def commands(b, c, o, d, w):
    secondary = V if c == 1 else w
    return tuple(
        tuple(
            A * b[i] * x + d * o * c * b[1 - i] * y
            for x, y in zip(U, secondary, strict=True)
        )
        for i in range(2)
    )


def calibration(prior, d, w):
    """A component includes each command in both executions and observed O,s,J."""
    law = defaultdict(F)
    for c, probability in zip((1, -1, 0), prior, strict=True):
        if not probability:
            continue
        for b0, b1, o, s, j in product(SIGNS, repeat=5):
            x = commands((b0, b1), c, o, d, w)
            y = commands((b0, b1), c, s * o, d, w)
            law[o, s, j, x, y] += probability * (1 + j * RHO * c) / 32
    assert sum(law.values()) == 1
    return dict(law)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def precision(x):
    (a, b), (c, d) = COV
    det = a * d - b * c
    assert b == c and a > 0 and det > 0
    return ((d * x[0] - b * x[1]) / det, (a * x[1] - c * x[0]) / det)


def discriminator(means):
    """Equal priors and opposite means imply zero log likelihood ratio intercept."""
    return tuple(tuple(2 * z for z in precision(mu)) for mu in means)


def score(direction, x):
    return sum(dot(n, z) for n, z in zip(direction, x, strict=True))


def shifted_example(d):
    # A single post-shift execution with known C=-1 and O=+1. The two
    # candidate b pairs differ in both signs. Either queried bit suffices.
    candidate = (1, 1)
    original = commands(candidate, -1, 1, d, W)
    flipped = commands(candidate, -1, 1, d, negate(W))
    assert original != flipped
    for w, means in ((W, original), (negate(W), flipped)):
        assert commands(negate(candidate), -1, 1, d, w) == tuple(map(negate, means))
    first, second = discriminator(original), discriminator(flipped)
    # A nonzero minor certifies distinct separating hyperplanes.
    minor = first[0][0] * second[0][1] - first[0][1] * second[0][0]
    assert minor
    for point in product((0, 1, -1), repeat=4):
        x = (point[:2], point[2:])
        scores = (score(first, x), score(second, x))
        if scores[0] * scores[1] < 0:
            return {
                "C": -1,
                "O": 1,
                "candidates": (candidate, negate(candidate)),
                "original_mean": original,
                "flipped_mean": flipped,
                "original_direction": first,
                "flipped_direction": second,
                "minor": minor,
                "observation": x,
                "log_likelihood_ratios": scores,
            }
    raise AssertionError("No strict opposite decisions on the witness grid")


def secondary_power(law):
    # E[s x_0.y_0]. Independent centered noises make no contribution.
    return sum(p * s * dot(x[0], y[0]) for (_, s, _, x, y), p in law.items())


def study():
    rows = {}
    for name, prior in PRIORS.items():
        laws = {}
        cases = {}
        for d in AMPLITUDES:
            law = calibration(prior, d, W)
            flipped = calibration(prior, d, negate(W))
            assert law == flipped
            power = secondary_power(law)
            assert power == d**2 * sum(prior[:2])
            laws[d] = law
            cases[str(d)] = {
                "components": len(law),
                "same_after_axis_flip": law == flipped,
                "secondary_power": power,
            }
        same = laws[AMPLITUDES[0]] == laws[AMPLITUDES[1]]
        assert same == (sum(prior[:2]) == 0)
        rows[name] = {"prior": prior, "same_across_d": same, "cases": cases}
    return {
        "rows": rows,
        "shifted_examples": {str(d): shifted_example(d) for d in AMPLITUDES},
        "covariance": COV,
        "original_axis": W,
        "flipped_axis": negate(W),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
