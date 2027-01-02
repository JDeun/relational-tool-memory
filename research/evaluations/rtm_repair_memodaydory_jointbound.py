"""Post-hoc zero-regret certificate and history length stress, no model evaluation."""

import json
from fractions import Fraction
from functools import cache
from math import comb

from rtm_repair_memodaycopyplan_data import START, optimum
from rtm_repair_memodaydory_jointplan import (
    DENOM,
    NORMAL,
    ROOT,
    calibration,
    children,
    outcomes,
    spent,
)

SCALE = 6 * NORMAL
LENGTHS = (0, 1, 2, 4, 8, 16, 32, 64)


@cache
def terminal(s):
    """Joint masses across copying rates for keeping or flipping a site."""
    cells = outcomes(s)
    pooled = [tuple(map(sum, zip(*cells[i : i + 3], strict=True))) for i in (0, 3, 6)]
    options = []
    for i, n in enumerate((32 - sum(s[:5]), *s[:5]), 1):
        if n:
            keep = tuple(n * (p[0] - p[i]) for p in pooled)
            turn = tuple(n * p[i] for p in pooled)
            options.append((keep, turn))
    return tuple(options)


def solve(key, probe=False):
    """Maximize one linear functional or a lexicographic pair thereof.

    Payoffs are absolute likelihoods. Ties are resolved by the first option
    unless a secondary criterion is specified. No restricted visit order.
    """

    @cache
    def visit(s):
        if spent(s) == 8:
            choices = [max(options, key=key) for options in terminal(s)]
            total = tuple(map(sum, zip(*choices, strict=True)))
            if probe:
                weight = sum(row[0] for row in outcomes(s)[3:6])
                return (*total, weight * sum(s[5:]))
            return total
        return max(
            (
                tuple(x + y for x, y in zip(visit(a), visit(b), strict=True))
                for _, a, b in children(s)
            ),
            key=key,
        )

    result = visit(ROOT)
    visit.cache_clear()
    return result


def no_loss():
    """Bound each alternative separately over all null-optimal policies."""
    target = optimum(START, False)[0]
    bounds = []
    for i in (0, 2):
        # Both maximal and minimal feasible performance at zero null regret.
        for sign in (1, -1):
            result = solve(lambda v, i=i, sign=sign: (v[1], sign * v[i]))
            if (
                Fraction(result[1], SCALE) != target
                or Fraction(result[i], SCALE) != target
            ):
                raise ArithmeticError("Unlinked-optimal values are not constant")
            bounds.append(str(Fraction(result[i], SCALE)))
    probes = solve(lambda v: (v[1], v[3] if len(v) > 3 else 0), probe=True)
    if Fraction(probes[1], SCALE) != target or not all(
        0 < p < DENOM for p in calibration()
    ):
        raise ArithmeticError("Check common support and null optimum")
    return {
        "unlinked": str(target),
        "extrema": bounds,
        "maxReads": str(Fraction(probes[3], SCALE)),
    }


def learning(n):
    """Optimize for n previous episodes under stable reliability. Then switch."""
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative episode count")
    payoff = [[0] * 3 for _ in range(3)]
    for k in range(n + 1):
        a, b, c = (p**k * (DENOM - p) ** (n - k) for p in calibration())
        reward = solve(lambda v, a=a, b=b, c=c: a * v[0] + b * v[1] + c * v[2])
        for prior, w in enumerate((a, b, c)):
            for current, value in enumerate(reward):
                payoff[prior][current] += comb(n, k) * w * value
    return [[Fraction(x, SCALE * DENOM**n) for x in row] for row in payoff]


def certificate():
    bound = no_loss()
    known = [Fraction(solve(lambda v, i=i: v[i])[i], SCALE) for i in range(3)]
    ceiling = sum(known) / 3
    stats = {}
    last = Fraction(bound["unlinked"])
    for n in LENGTHS:
        matrix = learning(n)
        mean = sum(row[i] for i, row in enumerate(matrix)) / 3
        if not last <= mean <= ceiling:
            raise ArithmeticError(
                "Expected nondecreasing Bayes value bounded by perfect knowledge"
            )
        if n == 0 and any(v != last for row in matrix for v in row):
            raise ArithmeticError("Uninformed rule differs from standard control")
        stats[n] = {
            "stable": float(mean),
            "matrix": [list(map(float, row)) for row in matrix],
        }
        last = mean
    return {
        "constraint": bound,
        "known": list(map(float, known)),
        "upper": float(ceiling),
        "lengths": stats,
        "layout": "Each matrix: past link by current link. Both axes linked, independent, reversed. Extrema: linked max/min then reversed max/min under optimal independent hits.",
    }


if __name__ == "__main__":
    print(json.dumps(certificate(), sort_keys=True, allow_nan=False))
