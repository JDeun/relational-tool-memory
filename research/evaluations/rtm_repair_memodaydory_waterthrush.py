"""WATERTHRUSH. Exact value of testing the actuator for two distinct decisions."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from typing import NamedTuple

SIGNS = (1, -1)
PRICES = (Q(0), Q(1, 128), Q(1, 32), Q(1, 8))
POLICIES = ("never", "always", "identify", "answer")


def channel(reading, true, denominator):
    return Q(denominator - 1 if reading == true else 1, denominator)


def joint(readings):
    """Marginalize all unobserved variables into two possible audit branches."""
    ce, ek, h, first, second = readings
    branches = {reply: defaultdict(Q) for reply in SIGNS}
    for c, e, k, o, x, y in product(SIGNS, repeat=6):
        mass = (
            channel(c, 1, 4)
            * channel(e, 1, 4)
            * channel(k, 1, 4)
            / 8  # independent fair O and two command signs
            * channel(ce, c * e, 4)
            * channel(ek, e * k, 4)
            * channel(h, o, 4)
            * channel(first, x, 8)
            * channel(second, y, 8)
        )
        target = y if c * o > 0 else x
        for reply in SIGNS:
            branches[reply][(c, e), target] += mass * channel(reply, k, 8)
    return branches


class Scores(NamedTuple):
    mass: Q
    pair: Q
    accuracy: Q


def best(tables):
    """Maximize the two marginals separately, in units of joint probability."""
    pair, answer = defaultdict(Q), defaultdict(Q)
    for table in tables:
        for (law, target), amount in table.items():
            pair[law] += amount
            answer[target] += amount
    return Scores(sum(pair.values()), max(pair.values()), max(answer.values()))


def values(branches):
    # Without a test the two replies must be integrated before deciding.
    no = best(branches.values())
    with_test = [best([table]) for table in branches.values()]
    yes = Scores(*map(sum, zip(*with_test, strict=True)))
    assert no.mass == yes.mass and no.pair <= yes.pair and no.accuracy <= yes.accuracy
    return no, yes


def actions(no, yes, price):
    # The actual reply is still unobserved when comparing expected values.
    return {
        "never": False,
        "always": True,
        "identify": yes.pair - no.pair > no.mass * price,
        "answer": yes.accuracy - no.accuracy > no.mass * price,
    }


def evaluate(rows, price):
    by_policy = {name: defaultdict(Q) for name in POLICIES}
    differences = {f"{a}_{b}": Q(0) for a, b in combinations(POLICIES, 2)}
    agreement = Q(0)
    total = Q(0)
    for agree, no, yes in rows:
        total += no.mass
        if agree:
            agreement += no.mass
            assert no.accuracy == yes.accuracy == no.mass * Q(7, 8)
        choices = actions(no, yes, price)
        for a, b in combinations(POLICIES, 2):
            if choices[a] != choices[b]:
                differences[f"{a}_{b}"] += no.mass
        for policy, buy in choices.items():
            outcome = yes if buy else no
            stats = by_policy[policy]
            stats["pair"] += outcome.pair
            stats["accuracy"] += outcome.accuracy
            stats["rate"] += no.mass * buy
            stats["agree_rate" if agree else "conflict_rate"] += no.mass * buy
    assert total == 1 and agreement == Q(1, 2)
    for stats in by_policy.values():
        stats["agree_rate"] /= agreement
        stats["conflict_rate"] /= 1 - agreement
        stats["cost"] = stats["rate"] * price
        stats["net"] = stats["accuracy"] - stats["cost"]
    assert by_policy["answer"]["agree_rate"] == 0
    assert by_policy["answer"]["net"] == max(row["net"] for row in by_policy.values())
    return {"policies": by_policy, "disagreement": differences}


def study():
    rows = [(r[3] == r[4], *values(joint(r))) for r in product(SIGNS, repeat=5)]
    return {str(price): evaluate(rows, price) for price in PRICES}


if __name__ == "__main__":
    print(json.dumps(study(), default=str, separators=(",", ":"), sort_keys=True))
