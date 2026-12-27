"""PIHA. Finite independent histories of source and inspection errors.

Integrate the latent rates separately before combining their predictive
masses. A pair (no, yes) encodes odds without division. The adaptive
mixture adds the two unnormalized predictive pairs, so each transition
hypothesis receives its current-sample likelihood. The informed arm knows
the change flag only. All policies can be evaluated by the same direct
two-response decision table. History acquisition is a common sunk cost.
"""

import json
from fractions import Fraction as F
from functools import cache
from math import comb

Q = (3, 5, 7, 9, 11, 13)
E = (2, 5, 8, 11, 14)
ARMS = ("frequency", "beta", "retain", "mixture", "current", "informed")
REGIMES = ("retained", "reversed")
ACTIONS = ((0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1))


@cache
def predictive(grid, n, k):
    """Integrated (zero, one) masses, excluding count multiplicity."""
    weights = [v**k * (16 - v) ** (n - k) for v in grid]
    yes = sum(w * v for w, v in zip(weights, grid, strict=True))
    return 16 * sum(weights) - yes, yes


def errors(n, k, m, j):
    # With a symmetric grid, a reversal complements the old count
    # in a coordinate system where the latent rate is today's error.
    keep = predictive(E, n + m, k + j)
    flip = predictive(E, n + m, n - k + j)
    mixed = (keep[0] + flip[0], keep[1] + flip[1])
    return (
        (n + m - k - j, k + j),
        (n + m - k - j + 1, k + j + 1),
        keep,
        mixed,
        predictive(E, m, j),
        flip,
    )


def action(a, b, error):
    """Comparison after one passive bit. Rows are true A and true B."""
    good, bad = error
    a0, a1, b0, b1 = a * good, a * bad, b * bad, b * good
    gain = max(a0, b0) + max(a1, b1) - max(a, b) * (good + bad)
    if 64 * gain <= (a + b) * (good + bad):
        return int(b > a)
    return 2 + 2 * int(b0 > a0) + int(b1 > a1)


def policy(source, error):
    a, b = source
    return action(10 * a, 6 * b, error), action(6 * a, 10 * b, error)


def outcome(source, error, rule):
    """True predictive hit and purchase numerators on the same histories."""
    a, b = source
    good, bad = error
    hits = paid = 0
    for (x, y), act in zip(((10 * a, 6 * b), (6 * a, 10 * b)), rule, strict=True):
        if act < 2:
            hits += (x, y)[act] * (good + bad)
        else:
            first, second = ACTIONS[act]
            hits += (x * good, y * bad)[first] + (x * bad, y * good)[second]
            paid += (x + y) * (good + bad)
    return hits, paid


def evaluate(n, m):
    denominator = len(Q) * len(E) * 16 ** (2 * n + m + 3)
    # hits, paid, same rule as current-only, better, worse, tied utility
    totals = [[[0] * 6 for _ in ARMS] for _ in REGIMES]
    mass = [0, 0]
    err = [
        (comb(n, k) * comb(m, j), errors(n, k, m, j))
        for k in range(n + 1)
        for j in range(m + 1)
    ]
    for i in range(n + 1):
        source = predictive(Q, n, i)
        count = comb(n, i)
        for mult, table in err:
            weight = count * mult
            plans = [
                policy((n - i, i), table[0]),
                policy((n - i + 1, i + 1), table[1]),
                *(policy(source, e) for e in table[2:]),
            ]
            for idx in (0, 1):
                actual = table[5 if idx else 2]
                rules = (*plans[:5], plans[5 if idx else 2])
                cell = 16 * sum(source) * sum(actual)
                mass[idx] += cell * weight
                values = {rule: outcome(source, actual, rule) for rule in set(rules)}
                h, p = values[plans[4]]
                benchmark = 64 * h - p
                h, p = values[rules[-1]]
                upper = 64 * h - p
                for row, rule in zip(totals[idx], rules, strict=True):
                    h, p = values[rule]
                    net = 64 * h - p
                    if net > upper:
                        raise ArithmeticError("informed posterior bound failed")
                    row[0] += weight * h
                    row[1] += weight * p
                    if rule == plans[4]:
                        row[2] += weight * cell
                    row[3 if net > benchmark else 4 if net < benchmark else 5] += (
                        weight * cell
                    )
    if mass != [denominator] * 2:
        raise ArithmeticError("incomplete predictive mass")
    out = {}
    for j, name in enumerate(ARMS):
        rows = {}
        for idx, regime in enumerate(REGIMES):
            h, p, same, better, worse, tie = totals[idx][j]
            h0, p0 = totals[idx][4][:2]
            if better + worse + tie != denominator or same > tie:
                raise ArithmeticError("invalid contrast mass")
            rows[regime] = {
                "hits": F(h, denominator),
                "paid": F(p, denominator),
                "net": F(64 * h - p, 64 * denominator),
                "vsCurrent": F(64 * (h - h0) - p + p0, 64 * denominator),
                "samePlan": F(same, denominator),
                "better": F(better, denominator),
                "worse": F(worse, denominator),
                "tie": F(tie, denominator),
            }
        for key, op in (("mean", lambda a, b: (a + b) / 2), ("minimum", min)):
            rows[key] = {
                k: op(rows["retained"][k], rows["reversed"][k])
                for k in ("hits", "paid", "net")
            }
        out[name] = rows
    return out


def study():
    details, summary = {}, {}
    for n in (1, 4, 16, 64):
        for m in (0, 2, 8):
            key = f"{n}/{m}"
            result = evaluate(n, m)
            details[key] = result
            summary[key] = {
                "meanNet": {k: r["mean"]["net"] for k, r in result.items()},
                "minimumNet": {k: r["minimum"]["net"] for k, r in result.items()},
                "mixtureVsCurrent": {
                    regime: result["mixture"][regime]["vsCurrent"] for regime in REGIMES
                },
                "mixtureSamePlan": {
                    regime: result["mixture"][regime]["samePlan"] for regime in REGIMES
                },
            }
    return {
        "summary": summary,
        "details": details,
        "note": (
            "Keys are historical sample size per rate / current error pairs. "
            "SamePlan requires identical inspection and answer policies on both passive bits. "
            "Better, worse and tie weight histories by probability and compare conditional expected "
            "net against the current-only error estimate. All rates are integrated. Minimum takes "
            "the smaller of the two regime averages per metric. No history cost included."
        ),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, default=str, separators=(",", ":"), allow_nan=False
        )
    )
