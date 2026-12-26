"""LILY. Identify device persistence from ordered pairs of noisy channels."""

import json
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
LATENT = tuple(product(SIGNS, repeat=4))
ARMS = ("HH", "HL", "LH", "LL")


def worlds():
    """Three balanced laws on (T,S,U,V), including both positive endpoints."""
    return {
        "independent": {x: Q(1, 16) for x in LATENT},
        "within": {
            (t, s, u, v): (
                Q(3, 32) * ((u, v) == (t, s)) + Q(5, 32) * ((u, v) == (-s, -t))
            )
            for t, s, u, v in LATENT
        },
        "arbitrary": {
            (t, s, u, v): Q(5 - 3 * t * s, 20) * ((u, v) == (-s, -t))
            for t, s, u, v in LATENT
        },
    }


def recover(c):
    """Flat HH, HL, LH, LL to TU, TV, SU, SV, using inverse mixing on both axes."""
    h, x, y, l = map(Q, c)
    return (
        (9 * h - 3 * x - 3 * y + l) / 4,
        (-3 * h + 9 * x + y - 3 * l) / 4,
        (-3 * h + x + 9 * y - 3 * l) / 4,
        (h - 3 * x - 3 * y + 9 * l) / 4,
    )


def pair_law(latent, arm):
    """P(first,second) in --,-+,+-,++ order, marginalized over latent states."""
    if arm not in ARMS:
        raise ValueError("unknown channel pair")

    def contributions(t, s, u, v, p):
        a = 3 * t + s if arm[0] == "H" else t + 3 * s
        b = 3 * u + v if arm[1] == "H" else u + 3 * v
        return tuple(p * Q((4 + i * a) * (4 + j * b), 64) for i, j in PAIRS)

    cols = (contributions(*state, mass) for state, mass in latent.items())
    law = tuple(sum(col) for col in zip(*cols, strict=True))
    if len(law) != 4 or sum(law) != 1 or min(law) < 0:
        raise ArithmeticError("invalid observation distribution")
    return law


def correlation(pair):
    return 2 * (pair[0] + pair[3]) - 1


def moments(dist):
    def m(i, j):
        return sum(p * x[i] * x[j] for x, p in dist.items())

    return (m(0, 2), m(0, 3), m(1, 2), m(1, 3)), (m(0, 1), m(2, 3))


def endpoint(dist, within):
    if (
        sum(dist.values()) != 1
        or min(dist.values()) < 0
        or any(sum(p * x[i] for x, p in dist.items()) for i in range(4))
    ):
        raise ArithmeticError("latent law is invalid or unbalanced")
    cross, concurrent = moments(dist)
    laws = {arm: pair_law(dist, arm) for arm in ARMS}
    corr = tuple(map(correlation, laws.values()))
    if recover(corr) != cross or any(laws[k] != (Q(1, 4),) * 4 for k in ("HH", "LL")):
        raise ArithmeticError("diagonal laws or inverse failed")
    # At zero diagonals r=s and p+q=−10r/3. Hence |r|≤3/5 from |p|,|q|≤1.
    # Independence within each time gives |r−p|+|r−q|≤2, so |r|≤3/8.
    r, p, q, s = cross
    if r != s or 3 * (p + q) != -10 * r or max(abs(p), abs(q)) > 1:
        raise ArithmeticError("diagonal constraints failed")
    if within and (any(concurrent) or abs(r - p) + abs(r - q) > 2):
        raise ArithmeticError("within-time constraints failed")
    return {
        "latent": [dist[x] for x in LATENT],
        "concurrent": concurrent,
        "cross": cross,
        "observed": laws,
        "correlation": corr,
        "match": tuple(v[0] + v[3] for v in laws.values()),
    }


def evaluate():
    for state in LATENT:
        t, s, u, v = state
        obs = tuple(correlation(pair_law({state: Q(1)}, a)) for a in ARMS)
        if recover(obs) != (t * u, t * v, s * u, s * v):
            raise ArithmeticError("basis inversion failed")
        if abs(t * u - t * v) != 1 - u * v or abs(t * u - s * u) != 1 - t * s:
            raise ArithmeticError("within-time bound failed")
    cases = {}
    bounds = {"within": Q(3, 8), "arbitrary": Q(3, 5)}
    for name, dist in worlds().items():
        cases[name] = endpoint(dist, name != "arbitrary")
        if name in bounds:
            neg = {(t, s, -u, -v): p for (t, s, u, v), p in dist.items()}
            cases[name + "_negative"] = endpoint(neg, name == "within")
            if (cases[name]["cross"][0], cases[name + "_negative"]["cross"][0]) != (
                bounds[name],
                -bounds[name],
            ):
                raise ArithmeticError("extreme values not attained")
    return {
        "basis_checks": len(LATENT),
        "latent_order": LATENT,
        "arms": ARMS,
        "cross_order": ["TU", "TV", "SU", "SV"],
        "outcome_order": PAIRS,
        "intervals": {k: [-v, v] for k, v in bounds.items()},
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), default=str))
