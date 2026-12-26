"""SULFUR. Integrate all four latent tool worlds under marked and copied evidence."""

import json
from fractions import Fraction as Q
from itertools import product

SIGNS = (-1, 1)
PRIORS = (Q(1, 4), Q(1, 2), Q(3, 4))
RATES = (Q(1, 8), Q(1, 4), Q(3, 8))
MODES = ("early", "marked", "independent")


def histories():
    return tuple(
        (d, x1, x2, y1, y2)
        for d, x1, x2, y1, y2 in product((0, 1), SIGNS, SIGNS, SIGNS, SIGNS)
        if not d or y1 == y2
    )


def emission(actual, expected, rate):
    return 1 - rate if actual == expected else rate


def worlds(hist, pi, r, mode):
    """Each weight includes the fair sign prior and independent device prior."""
    d, x1, x2, y1, y2 = hist
    if mode not in MODES or (d and y1 != y2):
        raise ValueError("invalid model or copy")
    for u, v in product(SIGNS, repeat=2):
        prior = pi if u == v else 1 - pi
        weight = prior * Q(1, 4) * emission(x1, u, Q(1, 8)) * emission(x2, u, Q(1, 4))
        if mode != "early":
            weight *= emission(y1, v, r)
            if not d or mode == "independent":
                weight *= emission(y2, v, Q(1, 4))
        yield u, v, weight


def infer(hist, pi, r, mode):
    rows = tuple(worlds(hist, pi, r, mode))
    total = sum(w for _, _, w in rows)
    return (
        total,
        sum(u * w for u, _, w in rows) / total,
        sum(v * w for _, v, w in rows) / total,
        sum(w for u, v, w in rows if u == v) / total,
    )


def posterior(hist, pi, r):
    return infer(hist, pi, r, "marked")


def sign(mu):
    return 1 if mu >= 0 else -1


def score(pi, r, mode):
    """Score all forecasts with the true marked law, including copied responses."""
    hit = [Q(), Q()]
    mse = [Q(), Q()]
    mass = cause = Q()
    for hist in histories():
        _, a, b, p = infer(hist, pi, r, mode)
        for u, v, w in worlds(hist, pi, r, "marked"):
            mass += w
            cause += w * ((2 * p >= 1) == (u == v))
            for q, (value, mu) in enumerate(((u, a), (v, b))):
                hit[q] += w * (sign(mu) == value)
                mse[q] += w * (value - mu) ** 2
    if mass != 1:
        raise ArithmeticError("incorrect population")
    return {"hit": hit, "mse": mse, "cause": cause}


def trial(pi, r):
    rows = [posterior(hist, pi, r) for hist in histories()]
    if sum(t[0] for t in rows) != 1:
        raise ArithmeticError("history masses")
    return {
        "pi": pi,
        "r": r,
        "rows": rows,
        "scores": {m: score(pi, r, m) for m in MODES},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [trial(pi, r) for pi, r in product(PRIORS, RATES)],
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
    )
