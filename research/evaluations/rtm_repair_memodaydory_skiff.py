"""SKIFF. Exact context-wise estimation from one randomized audit per tool.

Only Z = D_k xor C_k and (when retained) the independently assigned k are
visible here. This does not characterize identifiability from full histories.
"""

import json
from fractions import Fraction as Q
from math import comb, lcm


def parity_error(v, w):
    return v + w - 2 * v * w


E = parity_error(Q(1, 4), Q(1, 8))
GRID = (Q(1, 4), Q(1, 2), Q(3, 4))
TIMES = (1, 2, 3)


def mismatch(p, k, e=E):
    # L_k = 1 exactly when F = 0 and T <= k.
    return e + (1 - 2 * e) * (1 - p) * k / 3


def infer(q_i, q_j, i, j):
    if i == j:
        raise ValueError("Distinct times required")
    slope = (q_j - q_i) / (j - i)
    e = q_i - slope * i
    return e, None if 2 * e == 1 else 1 - 3 * slope / (1 - 2 * e)


def aliases():
    # The third row allows continuous p. For k=3, e<1/2 and p on GRID,
    # sign(q_3-1/2)=sign(1/2-p) distinguishes all three grid values.
    rows = []
    for k, p, other, alt_e in (
        (1, Q(1, 2), Q(3, 4), Q(7, 20)),
        (2, Q(1, 2), Q(3, 4), Q(13, 32)),
        (3, Q(3, 4), Q(7, 8), Q(3, 8)),
    ):
        q = mismatch(p, k)
        if q != mismatch(other, k, alt_e):
            raise ArithmeticError("Unequal witnesses")
        rows.append({"k": k, "p": p, "e": E, "otherP": other, "otherE": alt_e, "q": q})
    pairs = [(Q(1, 4), Q(1, 8)), (Q(1, 5), Q(3, 16))]
    if any(parity_error(*x) != E for x in pairs):
        raise ArithmeticError("Incorrect joint error")
    return {
        "singleTime": rows,
        "k3GridIfErrorBelowHalf": "q3 - 1/2 = (1 - 2e)(1/2 - p)",
        "distinctTimes": "e = intercept, p = 1 - 3*slope/(1 - 2e)",
        "allPAtHalfError": Q(1, 2),
        "indistinguishableVW": pairs,
    }


def binomial(q, n):
    a, b = q.numerator, q.denominator
    return [comb(n, j) * a**j * (b - a) ** (n - j) for j in range(n + 1)]


def random_scores(p, n):
    # M = K(16 Z - 5). For IID K, E[M] = (28/3)(1-p).
    # Coefficients of P(x)^n for the integer-weight law of M + 15.
    # P Q' = n P' Q gives a recursion with only six terms per degree.
    law = {}
    for k in TIMES:
        q = mismatch(p, k)
        law[15 - 5 * k] = (1 - q) / 3
        law[15 + 11 * k] = q / 3
    d = lcm(*(v.denominator for v in law.values()))
    masses = {i: int(v * d) for i, v in law.items()}
    base = masses.pop(0)
    poly = [base**n]
    for j in range(1, max(masses) * n + 1):
        top = sum(
            ((n + 1) * i - j) * a * poly[j - i] for i, a in masses.items() if i <= j
        )
        term, rem = divmod(top, j * base)
        if rem or term < 0:
            raise ArithmeticError("Invalid coefficient")
        poly.append(term)
    if sum(poly) != d**n:
        raise ArithmeticError("Lost probability")
    return [(j - 15 * n, w) for j, w in enumerate(poly) if w]


def known_error(p, n, k):
    """k=None uses observed randomized times. Ignoring them gives k=2."""
    if k is None:
        scores = ((3 * v, w) for v, w in random_scores(p, n))
        scale = 28 * n
    else:
        scores = (
            (16 * m - 5 * n, w) for m, w in enumerate(binomial(mismatch(p, k), n))
        )
        scale = 2 * k * n
    mass = raw = square = bias = risk = outside = 0
    for v, w in scores:
        u = scale - v
        clipped = min(scale, max(0, u))
        mass += w
        outside += w * (clipped != u)
        err = u * p.denominator - scale * p.numerator
        raw += w * err
        square += w * err**2
        err += p.denominator * (clipped - u)
        bias += w * err
        risk += w * err**2
    if raw or risk > square:
        raise ArithmeticError("Invalid mean or projection")
    unit = scale * p.denominator
    return {
        "rawMSE": Q(square, mass * unit**2),
        "bias": Q(bias, mass * unit),
        "mse": Q(risk, mass * unit**2),
        "clipped": Q(outside, mass),
    }


def two_times(p, n):
    """Split n tools evenly between k=1 and k=3, estimating e too.

    Enforce e >= 0. If e >= 1/2 is estimated, abstain and use neutral 1/2.
    Otherwise solve the k=3 equation and project the result onto [0,1].
    """
    if n <= 0 or n % 2:
        raise ValueError("Positive even tool count required")
    h = n // 2
    first, last = (binomial(mismatch(p, k), h) for k in (1, 3))
    mass = sum(first) * sum(last)
    low = high = clipped = 0
    bias = risk = Q(0)
    for i, a in enumerate(first):
        for j, b in enumerate(last):
            w = a * b
            intercept = 3 * i - j  # in units 1/(2h)
            if intercept >= h:
                high += w
                est = Q(1, 2)
            else:
                low += w * (intercept < 0)
                c = max(0, intercept)
                est = Q(2 * h - c - 2 * j, 2 * (h - c))
            pred = max(0, min(1, est))
            clipped += w * (pred != est)
            bias += w * (pred - p)
            risk += w * (pred - p) ** 2
    return {
        "bias": bias / mass,
        "mse": risk / mass,
        "clipped": Q(clipped, mass),
        "negativeIntercept": Q(low, mass),
        "neutral": Q(high, mass),
    }


def run():
    rows = []
    for p in GRID:
        q = [mismatch(p, k) for k in TIMES]
        for i, j in ((1, 2), (1, 3), (2, 3)):
            if infer(q[i - 1], q[j - 1], i, j) != (E, p):
                raise ArithmeticError("Inversion failed")
        if sum(q) / 3 != q[1]:
            raise ArithmeticError("Pooled audit marginal")
        for n in (12, 48, 192):
            fixed = [known_error(p, n, k) for k in TIMES]
            random = known_error(p, n, None)
            rows.append(
                {
                    "p": p,
                    "n": n,
                    "q": q,
                    "fixed": fixed,
                    "uniformObserved": random,
                    "splitUnknown": two_times(p, n),
                    "strictRaw": fixed[0]["rawMSE"]
                    > fixed[1]["rawMSE"]
                    > fixed[2]["rawMSE"],
                    "strictClipped": fixed[0]["mse"]
                    > fixed[1]["mse"]
                    > fixed[2]["mse"],
                    "observedBetterThanPooled": random["mse"] < fixed[1]["mse"],
                }
            )
    return {
        "e": E,
        "identification": aliases(),
        "fixedOrder": TIMES,
        "uniformPooled": "Identical in law to fixed k=2 for independent times",
        "uniformObserved": "1 - 3 sum[k(16Z-5)]/(28n)",
        "knownRawBias": 0,
        "biasAndMse": "After clipping p to [0,1]",
        "splitUnknown": "n/2 each at 1 and 3, use p=1/2 for intercept >=1/2",
        "results": rows,
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, separators=(",", ":")))
