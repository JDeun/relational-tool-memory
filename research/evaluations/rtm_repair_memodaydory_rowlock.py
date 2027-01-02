"""ROWLOCK. Exact calibration and deployment with a possibly copied reading.

A single output bit indicates no request. In "left/right", Z1 selects
a branch; only a two-bit branch reads Z2. Output 1 flips the original answer.
Every cost is charged on deployment. Calibration size counts independent
events, each with a label and two readings, not independent readings.
"""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import product

ERRORS = (F(1, 16), F(1, 8), F(1, 4), F(3, 8), F(5, 8), F(7, 8))
COPIES = (F(0), F(1, 2), F(7, 8), F(1))
SIZES = (8, 32, 128)
COST = F(1, 64)
SCALE = COST.denominator
METHODS = ("none", "firstOnly", "independent", "estimated")


def joint(p, r):
    """Integer masses [Z1][Z2][E] and common denominator."""
    if not (0 <= p <= 1 and 0 <= r <= 1):
        raise ValueError("Expected probabilities")
    a, b = r.numerator, r.denominator
    w = (p.denominator - p.numerator, p.numerator)

    def mass(z, t, e):
        first = 3 if z == e else 1
        fresh = 3 if t == e else 1
        return w[e] * first * (4 * a * int(t == z) + (b - a) * fresh)

    cells = tuple(tuple((mass(z, t, 0), mass(z, t, 1)) for t in (0, 1)) for z in (0, 1))
    total = 16 * b * p.denominator
    if sum(sum(pair) for row in cells for pair in row) != total:
        raise ArithmeticError("Invalid sensor probabilities")
    return cells, total


def check_independence(p, r):
    """The per-event joint mass factors, hence so do the two binomial counts."""
    cells, total = joint(p, r)
    disagree = (1 - r) * F(3, 8)
    for e, prob in enumerate((1 - p, p)):
        for bit, rate in enumerate((1 - disagree, disagree)):
            observed = sum(cells[z][z ^ bit][e] for z in (0, 1))
            if F(observed, total) != prob * rate:
                raise ArithmeticError("Error bit and disagreement do not factor")
    return disagree


def _stop(pair):
    return str(int(pair[1] > pair[0]))


def policy(p, r, limit=2):
    """Backward induction with unnormalized masses and exact stop ties."""
    if limit not in (0, 1, 2):
        raise ValueError("Invalid request ceiling")
    prior = (p.denominator - p.numerator, p.numerator)
    if not limit:
        return _stop(prior)
    cells, total = joint(p, r)
    # Values are in units of 1/(64 * total). A second request, if
    # chosen, incurs its cost only on that branch's probability mass.
    reward = -total
    branches = []
    for row in cells:
        marginal = (row[0][0] + row[1][0], row[0][1] + row[1][1])
        stop = SCALE * max(marginal)
        ask = SCALE * sum(max(pair) for pair in row) - sum(marginal)
        if limit == 2 and ask > stop:
            reward += ask
            branches.append("".join(map(_stop, row)))
        else:
            reward += stop
            branches.append(_stop(marginal))
    if reward <= SCALE * max(prior) * (total // p.denominator):
        return _stop(prior)
    return "/".join(branches)


@dataclass(frozen=True)
class Value:
    accuracy: F
    first: F
    second: F

    @property
    def net(self):
        return self.accuracy - COST * (self.first + self.second)

    def public(self, oracle):
        loss = oracle.net - self.net
        if loss < 0:
            raise ArithmeticError("Exceeded the informed optimum")
        return {
            "accuracy": float(self.accuracy),
            "first": float(self.first),
            "second": float(self.second),
            "net": float(self.net),
            "regret": float(loss),
        }


@cache
def score(tree, p, r):
    """Evaluate the fixed policy under the true probabilities, never the fit."""
    cells, total = joint(p, r)
    branches = tree.split("/")
    hits = second = 0
    for z, row in enumerate(cells):
        action = branches[z] if len(branches) == 2 else tree
        for t, pair in enumerate(row):
            if len(action) == 2:
                second += sum(pair)
                answer = action[t]
            else:
                answer = action
            hits += pair[int(answer)]
    return Value(F(hits, total), F(int(len(branches) == 2)), F(second, total))


@cache
def binomial(n, p):
    """Integer numerators, including deterministic disagreement counts."""
    if n < 0 or not 0 <= p <= 1:
        raise ValueError("Invalid binomial parameters")
    a, b = p.numerator, p.denominator - p.numerator
    if not b:
        return (0,) * n + (1,), 1
    weights = [b**n]
    for k in range(n):
        q, rem = divmod(weights[-1] * (n - k) * a, (k + 1) * b)
        if rem:
            raise ArithmeticError("Inexact binomial recurrence")
        weights.append(q)
    total = p.denominator**n
    if sum(weights) != total:
        raise ArithmeticError("Missing calibration mass")
    return tuple(weights), total


def copy_estimate(n, j):
    if not 0 <= j <= n or n <= 0:
        raise ValueError("Invalid disagreement count")
    return F(max(0, 3 * n - 8 * j), 3 * n)


@cache
def fitted(n, k):
    """First three fits only see k. The last has one tree per possible j."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError("Invalid error count")
    p = F(k + 1, n + 2)
    frozen = tuple(policy(p, F(0), limit) for limit in range(3))
    estimated = tuple(policy(p, copy_estimate(n, j)) for j in range(n + 1))
    return frozen, estimated


@cache
def grouped(n, disagree):
    """Integrate over j once for each true copying regime and audit size."""
    weights, total = binomial(n, disagree)
    rows = []
    for k in range(n + 1):
        frozen, estimated = fitted(n, k)
        counts = Counter()
        for tree, mass in zip(estimated, weights, strict=True):
            counts[tree] += mass
        rows.append((frozen, tuple(counts.items())))
    return tuple(rows), total


def integrate(counts, total, p, r):
    if sum(counts.values()) != total:
        raise ArithmeticError("Policy probabilities do not sum to one")
    hits = first = second = F(0)
    for tree, mass in counts.items():
        value = score(tree, p, r)
        hits += mass * value.accuracy
        first += mass * value.first
        second += mass * value.second
    return Value(hits / total, first / total, second / total)


def calibrated(n, p, r):
    error_mass, error_den = binomial(n, p)
    rows, disagree_den = grouped(n, check_independence(p, r))
    choices = [Counter() for _ in METHODS]
    for k_mass, (fixed, reestimated) in zip(error_mass, rows, strict=True):
        for index, tree in enumerate(fixed):
            choices[index][tree] += k_mass * disagree_den
        for tree, j_mass in reestimated:
            choices[-1][tree] += k_mass * j_mass
    return {
        name: integrate(counts, error_den * disagree_den, p, r)
        for name, counts in zip(METHODS, choices, strict=True)
    }


def report():
    rows = []
    comparison = {"independent": Counter(), "firstOnly": Counter()}
    first_beats_both = 0
    for p, r in product(ERRORS, COPIES):
        tree = policy(p, r)
        oracle = score(tree, p, r)
        trials = {}
        for n in SIZES:
            values = calibrated(n, p, r)
            estimated = values["estimated"]
            difference = {}
            for control, totals in comparison.items():
                delta = estimated.net - values[control].net
                difference[control] = float(delta)
                totals["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
            first_gap = values["firstOnly"].net - max(
                values["independent"].net, estimated.net
            )
            first_beats_both += first_gap > 0
            trials[str(n)] = {
                "firstMinusBestTwoStageFit": float(first_gap),
                "rules": {name: item.public(oracle) for name, item in values.items()},
                "estimatedMinus": difference,
            }
        rows.append(
            {
                "error": str(p),
                "copy": str(r),
                "disagreement": str(check_independence(p, r)),
                "oracleTree": tree,
                "oracle": oracle.public(oracle),
                "alwaysKeepNet": float(1 - p),
                "alwaysReverseNet": float(p),
                "calibration": trials,
            }
        )
    count = len(rows) * len(SIZES)
    return {
        "cost": str(COST),
        "comparisons": count,
        "estimatedVs": {
            control: {k: totals[k] for k in ("win", "tie", "loss")}
            for control, totals in comparison.items()
        },
        "alwaysBeatsIndependence": comparison["independent"]["win"] == count,
        "firstOnlyCanBeatEstimated": comparison["firstOnly"]["loss"] > 0,
        "firstOnlyBeatsBothCount": first_beats_both,
        "worlds": rows,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
