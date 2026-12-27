"""ROCKJUMPER. Pay for a noisy reference, force a source, or stop."""

import json
from fractions import Fraction as Q
from functools import cache
from math import lcm
from typing import NamedTuple

ACTIONS = ("D", "force")
PRICE = {"D": Q(1, 32), "force": Q(1, 16)}
NEGATIVE = Q(1, 28)
ERROR = Q(1, 8)
SHARED = (Q(0), ERROR)


def agreed(shared):
    """P(A=B=Y), P(A=B=-Y) before conditioning on agreement."""
    good, bad = (1 - ERROR) ** 2, ERROR**2
    return (1 - shared) * good + shared * bad, (1 - shared) * bad + shared * good


def match(shared, action):
    """Match to D or to the known forced Y on a fresh accepted event."""
    good, bad = agreed(shared)
    error = {"D": ERROR, "force": Q(0)}[action]
    return ((1 - error) * good + error * bad) / (good + bad)


def future(shared):
    """Future (positive, negative) joint masses by report ++, --, +-, -+."""
    good, bad = agreed(shared)
    split = ERROR * (1 - ERROR)
    return tuple(
        ((1 - NEGATIVE) * a, NEGATIVE * b)
        for a, b in ((good, bad), (bad, good), (split, split), (split, split))
    )


# Every branch uses the same probability denominator. Prices and hits have
# a separate shared unit. This keeps all Bellman comparisons integral.
MATCH = {a: tuple(match(s, a) for s in SHARED) for a in ACTIONS}
BASE = lcm(*(p.denominator for pair in MATCH.values() for p in pair))
OBS = {a: tuple(int(p * BASE) for p in pair) for a, pair in MATCH.items()}
ROWS = tuple(zip(*(future(s) for s in SHARED), strict=True))
UNIT = lcm(
    *(p.denominator for row in ROWS for pair in row for p in pair),
    *(p.denominator for p in PRICE.values()),
)
PAY = {a: int(p * UNIT) for a, p in PRICE.items()}
MASS = tuple(tuple(int(p * UNIT) for pair in row for p in pair) for row in ROWS)


def hits(i, ii):
    """Stop with world weights i and ii. Compare joint masses, ties positive."""
    return sum(max(i * p + ii * r, i * n + ii * s) for p, n, r, s in MASS)


class Plan(NamedTuple):
    net: int
    correct: int
    d: int
    force: int
    first: str


def policy(horizon, limit, allowed):
    powers = [BASE**k for k in range(limit + 1)]

    @cache
    def solve(d_yes, d_no, f_yes, f_no):
        # A single ordered history, without binomial factors. Counts suffice
        # even when the next action depends on the earlier observations.
        remaining = limit - d_yes - d_no - f_yes - f_no
        i, ii = (
            d**d_yes * (BASE - d) ** d_no * f**f_yes * (BASE - f) ** f_no
            for d, f in zip(OBS["D"], OBS["force"], strict=True)
        )
        scale = powers[remaining]
        weight = (i + ii) * scale
        correct = horizon * hits(i, ii) * scale
        best = Plan(correct, correct, 0, 0, "stop")
        if not remaining:
            return best
        for action in allowed:
            if action == "D":
                yes = solve(d_yes + 1, d_no, f_yes, f_no)
                no = solve(d_yes, d_no + 1, f_yes, f_no)
            else:
                yes = solve(d_yes, d_no, f_yes + 1, f_no)
                no = solve(d_yes, d_no, f_yes, f_no + 1)
            # Strict comparison favors stopping, then the cheaper D.
            net = yes.net + no.net - PAY[action] * weight
            if net > best.net:
                best = Plan(
                    net,
                    yes.correct + no.correct,
                    yes.d + no.d + (action == "D") * weight,
                    yes.force + no.force + (action == "force") * weight,
                    action,
                )
        return best

    plan = solve(0, 0, 0, 0)
    solve.cache_clear()
    # Equal world prior. Future answers and reports never update calibration.
    denom = 2 * powers[limit]
    d, force = Q(plan.d, denom), Q(plan.force, denom)
    correct, net = Q(plan.correct, UNIT * denom), Q(plan.net, UNIT * denom)
    assert net == correct - d * PRICE["D"] - force * PRICE["force"]
    assert 0 <= d + force <= limit
    return {
        "first": plan.first,
        "D": d,
        "force": force,
        "bought": d + force,
        "hits": correct,
        "net": net,
    }


def compare(horizon, limit):
    single = {action: policy(horizon, limit, (action,)) for action in ACTIONS}
    both = policy(horizon, limit, ACTIONS)
    gain = both["net"] - max(row["net"] for row in single.values())
    assert gain >= 0
    return {**single, "both": both, "gain": gain, "strict": gain > 0}


def study():
    return {
        "limit": 16,
        "price": PRICE,
        "match_I_II": MATCH,
        "horizons": {n: compare(n, 16) for n in (64, 512, 4096)},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
