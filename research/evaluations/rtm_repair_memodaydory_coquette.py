"""COQUETTE: exact value of adaptive cause-specific checks with persistent faults."""

import json
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations_with_replacement, product

ACTIONS = "NEGLV"
PRICES = dict(zip(ACTIONS, (1, 1, 1, 1, 3), strict=True))
SIGNS = (1, -1)
LABELS = (1, -1, 0)
STATES = tuple(product(LABELS, SIGNS, SIGNS, (1, 0)))
PRIOR = tuple(
    (2 if c == 1 else 1)
    * (3 if k == 1 else 1)
    * (3 if g == 1 else 1)
    * (3 if link else 1)
    for c, k, g, link in STATES
)
BUDGET = 3


def signals(c, k, g, link):
    return dict(zip(ACTIONS, (c * k * g * link, k, g, 2 * link - 1, c), strict=True))


LIKELIHOODS = {
    (action, x): tuple(16 + 9 * x * signals(*state)[action] for state in STATES)
    for action, x in product(ACTIONS, SIGNS)
}


@cache
def observe(weights, action, x):
    """Each event multiplies the common denominator by 32."""
    return tuple(w * p for w, p in zip(weights, LIKELIHOODS[action, x], strict=True))


def predict(weights):
    masses = {
        c: sum(weights[i : i + 8]) for i, c in zip(range(0, 24, 8), LABELS, strict=True)
    }
    winner = max(masses, key=masses.get)
    return winner, masses[winner]


@dataclass(frozen=True)
class Outcome:
    # All masses include padding for unused checks, so policies share one scale.
    hits: int
    counts: tuple
    first: str = "stop"

    @property
    def price_units(self):
        return sum(n * PRICES[a] for n, a in zip(self.counts, ACTIONS, strict=True))

    @property
    def value(self):
        return 64 * self.hits - self.price_units


def stop(weights, left):
    return Outcome(predict(weights)[1] * 32**left, (0,) * len(ACTIONS))


def purchase(action, mass, positive, negative):
    counts = tuple(
        a + b + (mass if kind == action else 0)
        for kind, a, b in zip(ACTIONS, positive.counts, negative.counts, strict=True)
    )
    return Outcome(positive.hits + negative.hits, counts, action)


@cache
def adaptive(weights, left, allowed):
    best = stop(weights, left)
    if left:
        mass = sum(weights) * 32**left
        for action in ACTIONS:
            if action not in allowed:
                continue
            branches = [
                adaptive(observe(weights, action, x), left - 1, allowed) for x in SIGNS
            ]
            outcome = purchase(action, mass, *branches)
            if outcome.value > best.value:
                best = outcome
    return best


@cache
def fixed(weights, left, plan):
    if not plan:
        return stop(weights, left)
    action = plan[0]
    branches = [fixed(observe(weights, action, x), left - 1, plan[1:]) for x in SIGNS]
    return purchase(action, sum(weights) * 32**left, *branches)


def batch(weights, left):
    # Conditional on the persistent state, order leaves cost and the joint
    # report likelihood unchanged. Retain the first ordering of each multiset.
    best = stop(weights, left)
    for n in range(1, left + 1):
        for plan in combinations_with_replacement(ACTIONS, n):
            outcome = fixed(weights, left, plan)
            if outcome.value > best.value:
                best = outcome
    return best


def summarize(roots):
    total = sum(mass for mass, _ in roots)
    assert total == 4**4 * 32 ** (2 + BUDGET)
    checks = {
        action: Fraction(sum(o.counts[i] for _, o in roots), total)
        for i, action in enumerate(ACTIONS)
    }
    first = {
        action: Fraction(sum(m for m, o in roots if o.first == action), total)
        for action in ("stop", *ACTIONS)
    }
    accuracy = Fraction(sum(o.hits for _, o in roots), total)
    cost = Fraction(sum(o.price_units for _, o in roots), 64 * total)
    assert sum(first.values()) == 1
    assert 1 - first["stop"] <= sum(checks.values()) <= BUDGET * (1 - first["stop"])
    assert sum(checks[a] * PRICES[a] for a in ACTIONS) == cost * 64
    return {
        "accuracy": accuracy,
        "checks": checks,
        "cost": cost,
        "net": accuracy - cost,
        "first": first,
    }


def study():
    allowed = {"all": ACTIONS, "no_V": "NEGL", "N_only": "N", "V_only": "V", "none": ""}
    roots = {key: [] for key in (*allowed, "batch")}
    for x, y in product(SIGNS, repeat=2):
        weights = observe(observe(PRIOR, "N", x), "N", y)
        mass = sum(weights) * 32**BUDGET
        results = {
            key: adaptive(weights, BUDGET, actions) for key, actions in allowed.items()
        }
        results["batch"] = batch(weights, BUDGET)
        for key, outcome in results.items():
            assert results["none"].value <= outcome.value <= results["all"].value
            roots[key].append((mass, outcome))
    policies = {key: summarize(rows) for key, rows in roots.items()}
    gains = {
        key: policies["all"]["net"] - policies[key]["net"]
        for key in ("batch", "V_only")
    }
    return {
        "policies": policies,
        "net_gain": gains,
        "passes": all(v > 0 for v in gains.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
