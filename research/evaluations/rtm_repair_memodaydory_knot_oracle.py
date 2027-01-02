"""Independent KNOT joint-distribution audit using rational arithmetic."""

from fractions import Fraction
from itertools import product
from math import comb

_THETA = (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5))
_RELIABILITY = Fraction(3, 4)


def _coin(p, bit):
    return p if bit else 1 - p


def oracle(a, b, n, r, x):
    """Condition on a request count and cue by summing complete joint atoms.

    post[action][z] marginalizes the other, unobserved intervention. Both
    expected scores use the predictive distribution of the selected probe.
    """
    if (
        any(type(v) is not int for v in (a, b, n, r, x))
        or not 1 <= a <= 8
        or not 1 <= b <= 8
        or a == b
        or not 0 <= r <= n <= 8
        or x not in (0, 1)
    ):
        raise ValueError(
            "Expected distinct priors 1..8, 0 <= r <= n <= 8 and a bit cue"
        )
    priors = (Fraction(a, 9), Fraction(b, 9))
    j = int(b > a)
    mass = remote = before = Fraction(0)
    # Joint masses for [action][observed probe][target effect].
    cells = [[[Fraction(0) for _ in range(2)] for _ in range(2)] for _ in range(2)]
    for theta in _THETA:
        world_count = (
            Fraction(comb(n, r), len(_THETA)) * theta**r * (1 - theta) ** (n - r)
        )
        for location, e0, e1, z0, z1 in product((0, 1), repeat=5):
            weight = (
                world_count
                * _coin(theta, location == j)
                * _coin(priors[0], e0)
                * _coin(priors[1], e1)
                * _coin(_RELIABILITY, x == location)
                * _coin(_RELIABILITY, z0 == e0)
                * _coin(_RELIABILITY, z1 == e1)
            )
            target = (e0, e1)[location]
            mass += weight
            remote += weight * location
            before += weight * target
            cells[0][z0][target] += weight
            cells[1][z1][target] += weight

    post = []
    risk = []
    accuracy = []
    for action in cells:
        post.append(tuple(yes / (no + yes) for no, yes in action))
        # For each observation, score both targets under the posterior.
        risk.append(
            sum(
                no * prob**2 + yes * (1 - prob) ** 2
                for (no, yes), prob in zip(action, post[-1], strict=True)
            )
            / mass
        )
        accuracy.append(sum(max(no, yes) for no, yes in action) / mass)
    return {
        "mass": mass,
        "remote": remote / mass,
        "before": before / mass,
        "post": tuple(post),
        "risk": tuple(risk),
        "accuracy": tuple(accuracy),
    }
