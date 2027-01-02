"""GOLDBARB. Gaussian projection limit under one common answer bit.

Write X = aS + Z, with S fair and Z standard normal. The log likelihood
ratio is 2aX, so E[S|X] = tanh(aX). With source weight w, the posterior
mean of the requested bit is the weighted sum of the two means, also
when both underlying bits happen to agree. Conditional on their magnitudes
the two signs are independent and symmetric. Averaging the absolute sum
over signs gives (|u+v|+|u-v|)/2=max(u,v) for nonnegative u,v.
Consequently the optimal common bit hits with probability (1+E[max])/2.
The maximum's survival function is decreasing and its integral is bracketed
by equal-width right and left sums. These are discretization bounds, not
rigorous floating-point or special-function intervals.
"""

import json
from fractions import Fraction as Q
from functools import cache
from math import atanh, erfc, fsum, sqrt
from typing import NamedTuple

AMPLITUDE = 1.5
STEPS = 65536
COST = Q(1, 64)
RELIABILITY = Q(3, 4)
ROOT_TWO = sqrt(2.0)


class Bounds(NamedTuple):
    lower: float
    upper: float

    def report(self):
        return {
            "lower": self.lower,
            "upper": self.upper,
            "midpoint": (self.lower + self.upper) / 2,
        }


def cdf(x):
    return 0.5 * erfc(-x / ROOT_TWO)


def magnitude_cdf(t, a):
    """|tanh(aX)| has the same law conditional on either value of S."""
    if t <= 0:
        return 0.0
    if t >= 1:
        return 1.0
    u = atanh(t) / a
    return cdf(u - a) - cdf(-u - a)


def bracket(weight, a, steps):
    if not 0 < weight < 1 or a <= 0 or steps < 1:
        raise ValueError("invalid projection integral")
    w = float(weight)

    def survival(i):
        z = i / steps
        return 1 - magnitude_cdf(z / w, a) * magnitude_cdf(z / (1 - w), a)

    # Interior terms are common. Survival at 0 is one, at 1 zero.
    common = fsum(survival(i) for i in range(1, steps))
    return Bounds(common / steps, (common + 1) / steps)


def weight(m):
    if not 0 <= m <= 1:
        raise ValueError("m must be a posterior magnitude")
    return Q(1, 2) + Q(21, 64) * m


def branches(m):
    # By sign symmetry assume the current posterior mean is nonnegative.
    for y in (1, -1):
        z = 1 + y * RELIABILITY * m
        yield z / 2, abs((m + y * RELIABILITY) / z)


@cache
def scores(m, a, steps):
    w = weight(m)
    maximum = bracket(w, a, steps)
    bayes = Bounds((1 + maximum.lower) / 2, (1 + maximum.upper) / 2)
    # With one stored input sign the other target source agrees half the time.
    one = 0.5 + float(w) * (cdf(a) - 0.5)
    clean = (1 + float(w)) / 2
    if one > bayes.upper or clean < bayes.lower:
        raise ArithmeticError("violated information bounds")
    return {
        "noiseless": Bounds(clean, clean),
        "single": Bounds(one, one),
        "bayes": bayes,
        "maximum": maximum,
    }


def change(after, before):
    return Bounds(after.lower - before.upper, after.upper - before.lower)


def decision(gain, cost):
    if gain.lower > cost:
        return "buy"
    if gain.upper <= cost:
        return "stop"
    return "unresolved"


def case(m, a, steps, cost):
    before = scores(m, a, steps)
    results = list(branches(m))
    if sum(p for p, _ in results) != 1 or sum(p * x for p, x in results) != max(
        m, RELIABILITY
    ):
        raise ArithmeticError("wrong auxiliary posterior")
    modes = {}
    for name in ("noiseless", "single", "bayes"):
        expected = Bounds(
            *(
                fsum(
                    float(p) * scores(updated, a, steps)[name][j]
                    for p, updated in results
                )
                for j in (0, 1)
            )
        )
        gain = change(expected, before[name])
        if gain.upper < -1e-14:
            raise ArithmeticError("negative value of free information")
        modes[name] = {
            "hit": before[name].report(),
            "after": expected.report(),
            "gross_gain": gain.report(),
            "net_gain": change(gain, Bounds(float(cost), float(cost))).report(),
            "decision": decision(gain, float(cost)),
        }
    analytic = Q(21, 128) * (max(m, RELIABILITY) - m)
    if abs(float(analytic) - modes["noiseless"]["gross_gain"]["midpoint"]) > 1e-14:
        raise ArithmeticError("noiseless gain mismatch")
    modes["noiseless"]["decision"] = "buy" if analytic > cost else "stop"
    return {
        "m": str(m),
        "w": str(weight(m)),
        "maximum": before["maximum"].report(),
        "posteriors": [{"mass": str(p), "m": str(x)} for p, x in results],
        "noiseless_gain_exact": str(analytic),
        "modes": modes,
        "bayes_minus_single": change(before["bayes"], before["single"]).report(),
        "noiseless_minus_bayes": change(before["noiseless"], before["bayes"]).report(),
    }


def audit():
    rows = [case(Q(i, 16), AMPLITUDE, STEPS, COST) for i in range(17)]
    choices = {
        name: [r["m"] for r in rows if r["modes"][name]["decision"] == "buy"]
        for name in ("noiseless", "single", "bayes")
    }
    uncertain = [
        r["m"] for r in rows if r["modes"]["bayes"]["decision"] == "unresolved"
    ]
    changed = {
        name: [
            r["m"]
            for r in rows
            if r["m"] not in uncertain
            and r["modes"][name]["decision"] != r["modes"]["bayes"]["decision"]
        ]
        for name in ("noiseless", "single")
    }
    return {
        "amplitude": AMPLITUDE,
        "intervals": STEPS,
        "auxiliary_cost": str(COST),
        "hit_discretization_width": 1 / (2 * STEPS),
        "gain_discretization_width": 1 / STEPS,
        "buy_at": choices,
        "bayes_disagrees_with": changed,
        "unresolved": uncertain,
        "rows": rows,
        "derivation": __doc__,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
