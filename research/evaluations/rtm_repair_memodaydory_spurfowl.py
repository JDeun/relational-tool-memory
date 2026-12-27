"""SPURFOWL. Optimize under an assumed redraw rate and score under the true law."""

import json
from fractions import Fraction as Q
from itertools import permutations, product
from math import prod
from typing import NamedTuple

SIGNS = (1, -1)
TYPES = range(3)
ORDERS = tuple(permutations((1, -1, 0)))
REPORTS = tuple(product(SIGNS, repeat=3))
STATES = tuple(product(SIGNS, ORDERS))
RATES = (Q(0), Q(1, 4), Q(1))
PRICE = Q(1, 64)
LIMIT = 2
BASE = 32
# Common denominator of a joint mass for old and current reports, R and current z.
DENOM = len(STATES) * len(ORDERS) * BASE**6


def likelihood(reports, order, relation):
    return prod(16 + 9 * x * relation * z for x, z in zip(reports, order, strict=True))


def branches(old, current):
    """Marginalize old z. A redraw includes the old permutation among its options."""
    history = {z: likelihood(old, z, 1) for z in ORDERS}
    total = sum(history.values())
    kept, redrawn = [], []
    for relation, z in STATES:
        current_weight = likelihood(current, z, relation)
        kept.append(len(ORDERS) * history[z] * current_weight)
        redrawn.append(total * current_weight)
    return tuple(kept), tuple(redrawn)


def mixture(kept, redrawn, rate):
    """Return unnormalized weights, retaining the denominator factor of rate."""
    a, b = rate.as_integer_ratio()
    return tuple((b - a) * x + a * y for x, y in zip(kept, redrawn, strict=True))


def observe(weights, kind, response):
    # Calibration fixes its own relation to +1, leaving the target R unknown.
    return tuple(
        w * (16 + 9 * response * z[kind])
        for w, (_, z) in zip(weights, STATES, strict=True)
    )


class Plan(NamedTuple):
    # Branches are in response order (+1, -1). A leaf has only an answer.
    kind: int | None
    answer: int | None
    children: tuple


class Score(NamedTuple):
    hits: int
    tests: int

    def objective(self):
        return PRICE.denominator * self.hits - PRICE.numerator * self.tests


def combine(children, mass):
    positive, negative = children
    return Score(
        positive.hits + negative.hits,
        mass + positive.tests + negative.tests,
    )


def optimize(weights, remaining):
    """All subtree values have scale BASE**remaining relative to incoming weights."""
    scale = BASE**remaining
    positive = sum(weights[: len(ORDERS)])
    negative = sum(weights[len(ORDERS) :])
    answer = 1 if positive >= negative else -1
    best = Plan(None, answer, ())
    value = Score(max(positive, negative) * scale, 0)
    if remaining:
        for kind in TYPES:
            plans, scores = zip(
                *(optimize(observe(weights, kind, x), remaining - 1) for x in SIGNS),
                strict=True,
            )
            candidate = combine(scores, (positive + negative) * scale)
            # Strict improvement preserves stop, then the lowest kind on a tie.
            if candidate.objective() > value.objective():
                best = Plan(kind, None, plans)
                value = candidate
    return best, value


def score(plan, weights, remaining):
    """Use the frozen actions AND leaf answers even if the true rate differs."""
    scale = BASE**remaining
    if plan.kind is None:
        hits = sum(
            w
            for w, (relation, _) in zip(weights, STATES, strict=True)
            if relation == plan.answer
        )
        return Score(hits * scale, 0)
    assert remaining > 0
    children = (
        score(child, observe(weights, plan.kind, x), remaining - 1)
        for x, child in zip(SIGNS, plan.children, strict=True)
    )
    return combine(children, sum(weights) * scale)


def report(value, denominator):
    hits = Q(value.hits, denominator)
    tests = Q(value.tests, denominator)
    assert 0 <= hits <= 1 and 0 <= tests <= LIMIT
    return {"hits": hits, "tests": tests, "net": hits - PRICE * tests}


def conditional(assumed):
    """Integrate histories by actual probability, never uniformly over sign triples."""
    totals = [Score(0, 0), Score(0, 0)]
    masses = [0, 0]
    for old, current in product(REPORTS, repeat=2):
        laws = branches(old, current)
        plan, optimal = optimize(mixture(*laws, assumed), LIMIT)
        values = [score(plan, weights, LIMIT) for weights in laws]
        assert mixture(*values, assumed) == optimal
        for i, value in enumerate(values):
            masses[i] += sum(laws[i])
            totals[i] = Score(
                totals[i].hits + value.hits, totals[i].tests + value.tests
            )
    assert masses == [DENOM, DENOM]
    return tuple(report(value, DENOM * BASE**LIMIT) for value in totals)


def study():
    outcomes = {h: conditional(h) for h in RATES}
    rows = {}
    for actual in RATES:
        policies = {}
        for name, assumption in (("known", actual), ("trust", Q(0)), ("ignore", Q(1))):
            kept, redrawn = outcomes[assumption]
            overall = {k: (1 - actual) * kept[k] + actual * redrawn[k] for k in kept}
            policies[name] = {
                "assumed": assumption,
                "kept": kept,
                "redrawn": redrawn,
                "overall": overall,
            }
        assert all(
            policies["known"]["overall"]["net"] >= p["overall"]["net"]
            for p in policies.values()
        )
        rows[str(actual)] = policies
    # At endpoint rates the zero-mass branch is a counterfactual diagnostic only.
    return {
        "rows": rows,
        "branch_weights": {str(h): {"kept": 1 - h, "redrawn": h} for h in RATES},
        "price": PRICE,
        "limit": LIMIT,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
