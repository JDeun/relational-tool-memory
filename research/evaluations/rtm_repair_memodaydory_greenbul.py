"""GREENBUL: correct a stored report without rewriting the sampling policy."""

import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import permutations, product

SIGNS = (-1, 1)
KINDS = range(3)
STATES = tuple(product(SIGNS, permutations((-1, 0, 1))))
BUDGET = 3
PRICE_DENOM = 64


def update(weights, kind, response, ordinary=False):
    """Unnormalized posterior numerator, with a factor of 32 per observation."""
    return tuple(
        w * (16 + 9 * response * z[kind] * (r if ordinary else 1))
        for w, (r, z) in zip(weights, STATES, strict=True)
    )


def decide(weights):
    negative = sum(weights[: len(STATES) // 2])
    positive = sum(weights[len(STATES) // 2 :])
    return (1, positive) if positive >= negative else (-1, negative)


@cache
def plan(weights, left):
    """Value scaled by 64 * 32**left, including current evidence mass."""
    scale = 32**left
    best = PRICE_DENOM * decide(weights)[1] * scale
    action = None
    if left:
        cost = sum(weights) * scale
        for kind in KINDS:
            value = sum(plan(update(weights, kind, x), left - 1)[0] for x in SIGNS)
            if value - cost > best:
                best, action = value - cost, kind
    return best, action


@dataclass
class Leaf:
    choices: tuple
    responses: dict
    answer: int
    corrected: int
    actual_weights: tuple


def paths(initial, corrupt):
    """Branch on actual reports. Only recorded evidence can guide the policy."""

    def walk(recorded, actual, choices, responses):
        kind = plan(recorded, BUDGET - len(choices))[1]
        if kind is None:
            yield Leaf(
                choices, responses, decide(recorded)[0], decide(actual)[0], actual
            )
            return
        key = kind, choices.count(kind) + 1
        for x in SIGNS:
            reported = -x if corrupt and not choices else x
            yield from walk(
                update(recorded, kind, reported),
                update(actual, kind, x),
                (*choices, kind),
                {**responses, key: x},
            )

    return tuple(walk(initial, initial, (), {}))


def intersect(initial, a, b):
    """Return joint mass by state on a common 2*BUDGET-observation scale."""
    if any(a[k] != b[k] for k in a.keys() & b.keys()):
        return None
    evidence = a | b
    weights = initial
    for (kind, _), x in evidence.items():
        weights = update(weights, kind, x)
    factor = 32 ** (2 * BUDGET - len(evidence))
    return tuple(w * factor for w in weights)


def compare(initial):
    bad, clean = paths(initial, True), paths(initial, False)
    marginals = [[0] * len(STATES) for _ in bad + clean]
    totals = Counter()
    for i, a in enumerate(bad):
        for j, b in enumerate(clean, start=len(bad)):
            weights = intersect(initial, a.responses, b.responses)
            if weights is None:
                continue
            assert a.choices[:1] == b.choices[:1]
            assert b.answer == b.corrected
            if not a.choices:
                assert a.answer == a.corrected == b.answer
            mass = sum(weights)
            totals["mass"] += mass
            totals["started"] += mass * bool(a.choices)
            totals["changed"] += mass * (a.choices[1:] != b.choices[1:])
            totals["different"] += mass * (a.corrected != b.answer)
            totals["bad_count"] += mass * len(a.choices)
            totals["clean_count"] += mass * len(b.choices)
            for s, (r, _) in enumerate(STATES):
                w = weights[s]
                marginals[i][s] += w
                marginals[j][s] += w
                totals["bad"] += w * (r == a.answer)
                totals["fixed"] += w * (r == a.corrected)
                totals["clean"] += w * (r == b.answer)
                totals["gained"] += w * (a.answer != r == a.corrected)
                totals["lost"] += w * (a.answer == r != a.corrected)
    # Check every leaf and every latent state, even if only one policy queried it.
    for leaf, marginal in zip(bad + clean, marginals, strict=True):
        scale = 32 ** (2 * BUDGET - len(leaf.choices))
        assert marginal == [w * scale for w in leaf.actual_weights]
    assert totals["mass"] == sum(initial) * 32 ** (2 * BUDGET)
    assert totals["fixed"] - totals["bad"] == totals["gained"] - totals["lost"]
    assert totals["different"] <= totals["changed"] <= totals["started"]
    assert (
        PRICE_DENOM * totals["clean"] - totals["clean_count"]
        == plan(initial, BUDGET)[0] * 32**BUDGET
    )
    return totals


def study():
    totals = Counter()
    for ordinary in product(SIGNS, repeat=3):
        weights = (1,) * len(STATES)
        for kind, x in enumerate(ordinary):
            weights = update(weights, kind, x, ordinary=True)
        totals.update(compare(weights))
    mass = totals["mass"]
    assert mass == len(STATES) * 32 ** (3 + 2 * BUDGET)

    def metrics(answer, count):
        accuracy = Fraction(totals[answer], mass)
        checks = Fraction(totals[count], mass)
        return {
            "accuracy": accuracy,
            "checks": checks,
            "net": accuracy - checks / PRICE_DENOM,
        }

    return {
        "started": Fraction(totals["started"], mass),
        "skipped": Fraction(mass - totals["started"], mass),
        "choices_changed": Fraction(totals["changed"], mass),
        "choices_changed_given_start": (
            Fraction(totals["changed"], totals["started"])
            if totals["started"]
            else None
        ),
        "corrupt": metrics("bad", "bad_count"),
        "corrected": metrics("fixed", "bad_count"),
        "clean": metrics("clean", "clean_count"),
        "gained": Fraction(totals["gained"], mass),
        "lost": Fraction(totals["lost"], mass),
        "corrected_clean_disagreement": Fraction(totals["different"], mass),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
