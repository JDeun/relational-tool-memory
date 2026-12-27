"""APALIS. Exact value of conditioning calibration on records and earlier replies."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import permutations, product
from math import prod
from typing import NamedTuple

SIGNS = (1, -1)
TYPES = (0, 1, 2)
STATES = tuple(product(SIGNS, permutations((1, -1, 0))))
RECORDS = tuple(product(SIGNS, repeat=3))
STOP = "stop"
PRICES = (Q(0), Q(1, 64), Q(1, 16))
DENOM = len(STATES) * 32**3


def observe(record):
    """Joint weights for the three ordinary reports, denominator DENOM."""
    return tuple(
        prod(16 + 9 * b * r * z[j] for j, b in enumerate(record)) for r, z in STATES
    )


def branch(weights, j, b):
    """Force +1 in a new event. Its likelihood depends on z but not the old R."""
    return tuple(
        w * (16 + 9 * b * z[j]) for w, (_, z) in zip(weights, STATES, strict=True)
    )


class Value(NamedTuple):
    # Entries are unconditional contributions within a parent branch, before
    # division by the weight of that branch. STOP is first in every tie.
    accuracy: Q
    checks: Q
    first: str
    change: bool

    def net(self, price):
        return self.accuracy - price * self.checks


def stop(weights):
    positive = sum(w for w, (r, _) in zip(weights, STATES, strict=True) if r == 1)
    negative = sum(weights) - positive
    return Value(Q(max(positive, negative)), Q(0), STOP, False)


def purchase(weights, j, children):
    plus, minus = children
    # The chosen first type must be the same for both potential responses.
    # A different next type, including stop vs continue, counts once per prefix.
    return Value(
        (plus.accuracy + minus.accuracy) / 32,
        sum(weights) + (plus.checks + minus.checks) / 32,
        str(j),
        plus.first != minus.first,
    )


def adaptive(weights, left, price):
    best = stop(weights)
    if left:
        for j in TYPES:
            children = [adaptive(branch(weights, j, b), left - 1, price) for b in SIGNS]
            candidate = purchase(weights, j, children)
            if candidate.net(price) > best.net(price):
                best = candidate
    return best


def plans(left):
    """Prefix order implements stop then lower type index, allowing repeats."""
    yield ()
    if left:
        for j in TYPES:
            for tail in plans(left - 1):
                yield (j, *tail)


@cache
def fixed(weights, plan):
    if not plan:
        return stop(weights)
    j = plan[0]
    children = [fixed(branch(weights, j, b), plan[1:]) for b in SIGNS]
    value = purchase(weights, j, children)
    assert not value.change and value.checks == len(plan) * sum(weights)
    return value


def summarize(weights, chosen, price):
    acc = sum(x.accuracy for x in chosen) / DENOM
    checks = sum(x.checks for x in chosen) / DENOM
    actions = {k: Q(0) for k in (STOP, "0", "1", "2")}
    change = Q(0)
    for w, x in zip(weights, chosen, strict=True):
        p = Q(sum(w), DENOM)
        actions[x.first] += p
        change += p * x.change
    assert sum(actions.values()) == 1 and change <= 1 - actions[STOP]
    return {
        "accuracy": acc,
        "checks": checks,
        "net": acc - price * checks,
        "first": actions,
        "change_mass": change,
    }


def compare(weights, limit, price):
    choices = tuple(plans(limit))
    batches = {plan: tuple(fixed(w, plan) for w in weights) for plan in choices}
    blind = max(choices, key=lambda k: sum(v.net(price) for v in batches[k]))
    observed = [
        max(choices, key=lambda k: batches[k][i].net(price))
        for i in range(len(weights))
    ]
    arms = {
        "adaptive": [adaptive(w, limit, price) for w in weights],
        "observed": [batches[k][i] for i, k in enumerate(observed)],
        "blind": batches[blind],
        "skip": batches[()],
    }
    results = {k: summarize(weights, v, price) for k, v in arms.items()}
    gains = {
        f"{a}_over_{b}": results[a]["net"] - results[b]["net"]
        for a, b in (
            ("adaptive", "observed"),
            ("observed", "blind"),
            ("blind", "skip"),
            ("adaptive", "blind"),
            ("adaptive", "skip"),
        )
    }
    assert min(gains.values()) >= 0
    assert all(results[k]["change_mass"] == 0 for k in ("observed", "blind", "skip"))
    return {**results, "gains": gains, "blind_plan": blind, "observed_plans": observed}


def study():
    weights = [observe(x) for x in RECORDS]
    assert sum(map(sum, weights)) == DENOM
    posterior = [Q(sum(w[:6]), sum(w)) for w in weights]
    assert all(p == Q(1, 2) for p in posterior)
    return {
        "records": RECORDS,
        "posterior_positive": posterior,
        "budgets": {
            str(n): {str(p): compare(weights, n, p) for p in PRICES} for n in (1, 2, 3)
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
