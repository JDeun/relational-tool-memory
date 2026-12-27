"""ROSEFINCH. Pay for a standard on agreement events or stop calibrating."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb
from typing import NamedTuple

SIGNS = (1, -1)
HORIZONS = (1, 8, 64, 512)
PRICES = (Q(1, 32), Q(1, 8))
LIMIT = 8
ERROR = Q(1, 8)
PRIOR_NEGATIVE = Q(1, 28)
WORLD_I = Q(1, 2)
PAIRS = tuple(product(SIGNS, repeat=2))


def channel(observed, true, error=ERROR):
    return (1 - error) if observed == true else error


def pair(a, b, truth, common):
    """Integrate the common flip before independent errors on A and B."""
    return sum(channel(t, truth, common) * channel(a, t) * channel(b, t) for t in SIGNS)


def conflict(common):
    """Probability that D dissents given A=B on a fresh balanced event."""
    agreement = disagreement = Q(0)
    for truth, a in PAIRS:
        mass = pair(a, a, truth, common) / 2
        agreement += mass
        disagreement += mass * channel(-a, truth)
    assert agreement == Q(25, 32)
    return disagreement / agreement


DISAGREE = (conflict(Q(0)), conflict(ERROR))


def evidence(n, d):
    """Return the likelihood of a specific ordered sequence in either world."""
    assert 0 <= d <= n
    return tuple(p**d * (1 - p) ** (n - d) for p in DISAGREE)


def posterior(n, d):
    left, right = evidence(n, d)
    return left / (left + right)


@cache
def joint(a, b, truth):
    prior = PRIOR_NEGATIVE if truth < 0 else 1 - PRIOR_NEGATIVE
    return tuple(prior * pair(a, b, truth, f) for f in (Q(0), ERROR))


def mass(p, a, b, y):
    left, right = joint(a, b, y)
    return p * left + (1 - p) * right


def decide(p, a, b):
    return 1 if mass(p, a, b, 1) >= mass(p, a, b, -1) else -1


@cache
def accuracy(p):
    # Answer separately after observing the new pair, without a test-time D.
    return sum(mass(p, a, b, decide(p, a, b)) for a, b in PAIRS)


class Outcome(NamedTuple):
    tests: Q
    hits: Q

    def net(self, price):
        return self.hits - price * self.tests

    def report(self, price):
        return {"tests": self.tests, "hits": self.hits, "net": self.net(price)}


def fixed(horizon, n):
    # A count has multiplicity C(n,d). Do not count a calibration as an answer.
    expected = total = Q(0)
    for d in range(n + 1):
        likelihood = comb(n, d) * sum(evidence(n, d)) / 2
        total += likelihood
        expected += likelihood * accuracy(posterior(n, d))
    assert total == 1
    return Outcome(Q(n), horizon * expected)


def adaptive(horizon, price, limit=LIMIT):
    @cache
    def solve(n, d):
        p = posterior(n, d)
        stop = Outcome(Q(0), horizon * accuracy(p))
        if n == limit:
            return stop
        # Only previous calibration outcomes affect the next purchase.
        dissent = p * DISAGREE[0] + (1 - p) * DISAGREE[1]
        yes, no = solve(n + 1, d + 1), solve(n + 1, d)
        buy = Outcome(
            1 + dissent * yes.tests + (1 - dissent) * no.tests,
            dissent * yes.hits + (1 - dissent) * no.hits,
        )
        return buy if buy.net(price) > stop.net(price) else stop

    return solve(0, 0)


def compare(horizon, price, limit=LIMIT):
    choices = [fixed(horizon, n) for n in range(limit + 1)]
    best = max(choices, key=lambda row: row.net(price))
    optimal = adaptive(horizon, price, limit)
    oracle = Outcome(Q(0), horizon * (accuracy(Q(1)) + accuracy(Q(0))) / 2)
    assert (
        oracle.net(price)
        >= optimal.net(price)
        >= best.net(price)
        >= choices[0].net(price)
    )
    return {
        "never": choices[0].report(price),
        "fixed": best.report(price),
        "adaptive": optimal.report(price),
        "oracle": oracle.report(price),
        "fixed_net": [x.net(price) for x in choices],
        "gain": optimal.net(price) - best.net(price),
        "ahead": optimal.net(price) > best.net(price),
    }


def study():
    # Even perfectly concordant observations may fail to justify a change.
    most = max(posterior(n, d) for n in range(LIMIT + 1) for d in range(n + 1))
    changed = any(
        decide(posterior(n, d), a, b) != decide(WORLD_I, a, b)
        for n in range(LIMIT + 1)
        for d in range(n + 1)
        for a, b in PAIRS
    )
    branches = {str(p): {str(h): compare(h, p) for h in HORIZONS} for p in PRICES}
    return {
        "dissent": DISAGREE,
        "max_world_i": most,
        "decision_can_change": changed,
        "budgets": branches,
        "wins": [
            [p, h]
            for p, rows in branches.items()
            for h, v in rows.items()
            if v["ahead"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
