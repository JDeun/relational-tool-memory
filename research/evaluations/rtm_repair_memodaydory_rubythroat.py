"""RUBYTHROAT. Predict C under an unknown population rate of joint faults."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb
from typing import NamedTuple

SIGNS = (1, -1)
PAIRS = tuple(product(SIGNS, repeat=2))
RATES = (Q(0), Q(1, 64), Q(1, 16), Q(1, 4))
PRICE = Q(1, 32)
PRIOR_MEAN = sum(RATES) / len(RATES)


def probability(r, c, e, k):
    ordinary = Q((2 + c) * (2 + e) * (2 + k), 64)
    return (1 - r) * ordinary + r * (c == e == k == -1)


def positive_pair(r):
    # Only +++ and --- give CE=EK=+1. All other cells scale by 1-r.
    return (1 - r) * Q(28, 64) + r


def likelihoods(n, count):
    # Common multiplicity cancels when updating the uniform prior.
    return tuple(p**count * (1 - p) ** (n - count) for p in map(positive_pair, RATES))


def predictive_rate(likelihood):
    # The single-device predictive joint law is affine in r. Condition on
    # this test device's products after averaging, not before.
    return sum(r * value for r, value in zip(RATES, likelihood, strict=True)) / sum(
        likelihood
    )


def report(reply, k):
    return Q(7 if reply == k else 1, 8)


class Rule(NamedTuple):
    buy: bool
    predictions: tuple[int, int]  # C decisions for positive and negative K reports


def decide(r, ce, ek):
    states = tuple((c, c * ce, c * ce * ek) for c in SIGNS)
    mass = tuple(probability(r, *state) for state in states)
    branches = [
        tuple(p * report(y, k) for p, (_, _, k) in zip(mass, states, strict=True))
        for y in SIGNS
    ]
    if sum(map(max, branches)) - max(mass) > PRICE * sum(mass):
        return Rule(True, tuple(1 if pos >= neg else -1 for pos, neg in branches))
    guess = 1 if mass[0] >= mass[1] else -1
    return Rule(False, (guess, guess))


def policy(r):
    return tuple(decide(r, *pair) for pair in PAIRS)


def learned(n):
    # Group binomial counts giving the same four decisions before scoring.
    weights = {r: defaultdict(Q) for r in RATES}
    for count in range(n + 1):
        likelihood = likelihoods(n, count)
        actions = policy(predictive_rate(likelihood))
        multiplicity = comb(n, count)
        for r, mass in zip(RATES, likelihood, strict=True):
            weights[r][actions] += mass * multiplicity
    assert all(sum(row.values()) == 1 for row in weights.values())
    return weights


def score(r, rules):
    # Only the scorer sees the true signs. The --- event includes independent
    # triple negatives as well as faults from the extra population component.
    hit = rate = joint_hit = Q(0)
    for c, e, k in product(SIGNS, repeat=3):
        p = probability(r, c, e, k)
        for actions, weight in rules.items():
            rule = actions[PAIRS.index((c * e, e * k))]
            rate += p * weight * rule.buy
            correct = sum(
                report(reply, k) * (answer == c)
                for reply, answer in zip(SIGNS, rule.predictions, strict=True)
            )
            hit += p * weight * correct
            if c == e == k == -1:
                joint_hit += weight * correct
    return {
        "accuracy": hit,
        "rate": rate,
        "net": hit - PRICE * rate,
        "triple": joint_hit,
    }


def mixture(rows):
    # Conditioning on --- changes the population weights even when r is uniform.
    combined = {}
    for method in rows["0"]:
        summary = {}
        for metric in rows["0"][method]:
            weights = {
                r: probability(r, -1, -1, -1) if metric == "triple" else Q(1)
                for r in RATES
            }
            summary[metric] = sum(
                weight * rows[str(r)][method][metric] for r, weight in weights.items()
            ) / sum(weights.values())
        combined[method] = summary
    return combined


def evaluate(n):
    adapted = learned(n)
    rows = {}
    for r in RATES:
        cell = {
            "fixed": score(r, {policy(Q(0)): Q(1)}),
            "prior": score(r, {policy(PRIOR_MEAN): Q(1)}),
            "learned": score(r, adapted[r]),
            "oracle": score(r, {policy(r): Q(1)}),
        }
        assert cell["oracle"]["net"] == max(row["net"] for row in cell.values())
        rows[str(r)] = cell
    pooled = mixture(rows)
    assert pooled["learned"]["net"] >= max(pooled[m]["net"] for m in ("fixed", "prior"))
    rows["mixed"] = pooled
    return rows


if __name__ == "__main__":
    study = {str(n): evaluate(n) for n in (0, 4, 16, 64, 256)}
    print(json.dumps(study, default=str, separators=(",", ":"), sort_keys=True))
