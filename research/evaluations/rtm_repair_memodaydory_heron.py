"""HERON. Exact decisions from likelihoods of observed responses only."""

import json
from fractions import Fraction
from itertools import product
from math import prod

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
CALLS = ("D", "V", "K")
POLICIES = ("none", *CALLS, "force", "adaptive", "hidden", "fresh")
COST = Fraction(1, 64)


def likelihood(history, state, q):
    """Joint mass of A,B,C,S,U and X,Y,R,T. L is independent."""
    x, y, r, t = state
    targets = (x * r, y * r, r, t, x * r * t)
    numerator = prod(
        n if sign == target else 16 - n
        for sign, target, n in zip(history, targets, (13, 14, 11, 12, 13), strict=True)
    )
    return (q if t == -1 else 1 - q) * Fraction(numerator, 8 * 16**5)


def posterior(history, q):
    weights = {
        state: likelihood(history, state, q) for state in product(SIGNS, repeat=4)
    }
    mass = sum(weights.values())
    return mass, {state: w / mass for state, w in weights.items()}


def outcomes(belief, u, action, copy_probability):
    """P(X,Y,response | history) under a given assumption about L."""
    responses = (None,) if action == "none" else SIGNS
    branches = {reply: dict.fromkeys(PAIRS, Fraction()) for reply in responses}
    for (x, y, r, t), weight in belief.items():
        if action == "none":
            branches[None][x, y] += weight
            continue
        target = {"D": x, "V": y, "K": 1}[action] * r * t
        correct = 15 if action == "D" else 12
        positive = Fraction(correct if target == 1 else 16 - correct, 16)
        if action == "D":
            positive += copy_probability * ((u == 1) - positive)
        branches[1][x, y] += weight * positive
        branches[-1][x, y] += weight * (1 - positive)
    return {reply: row for reply, row in branches.items() if any(row.values())}


def best_pair(row):
    return max(PAIRS, key=row.__getitem__)


def decide(policy, belief, u, link):
    if policy in ("none", *CALLS):
        choices = (policy,)
    elif policy == "force":
        choices = CALLS
    else:
        choices = ("none", *CALLS)
    assumed = {"fresh": 0, "hidden": Fraction(1, 2)}.get(policy, link)
    best_value = -1
    for action in choices:
        branches = outcomes(belief, u, action, assumed)
        value = sum(max(row.values()) for row in branches.values())
        if action != "none" and policy != "force":
            value -= COST
        if value > best_value:
            best_value = value
            selected = action
            answers = {reply: best_pair(row) for reply, row in branches.items()}
    return selected, answers


def record(score, mass, link, action, answers, prior, actual):
    """Score a frozen decision using the actual response law, including copies."""
    if action != "none":
        score[action] += mass
        score["calls"] += mass
        if link and action == "D":
            score["copy_d"] += mass
    for reply, row in actual.items():
        answer = answers[reply]
        score["joint"] += mass * row[answer]
        # Distinct consistent triples (X,Y,XY) agree on exactly one sign.
        total = sum(row.values())
        score["hit"] += mass * (total + 2 * row[answer]) / 3
        if answer != prior:
            score["changed"] += mass * total
            score["fixed"] += mass * row[answer]
            score["lost"] += mass * row[prior]


def scores(q):
    fields = ("joint", "hit", "calls", *CALLS, "fixed", "lost", "changed", "copy_d")
    totals = {policy: dict.fromkeys(fields, Fraction()) for policy in POLICIES}
    probability = Fraction()
    for history in product(SIGNS, repeat=5):
        mass, belief = posterior(history, q)
        probability += mass
        u = history[-1]
        prior = best_pair(outcomes(belief, u, "none", 0)[None])
        for link in (0, 1):
            for policy, score in totals.items():
                action, answers = decide(policy, belief, u, link)
                actual = outcomes(belief, u, action, link)
                assert sum(sum(row.values()) for row in actual.values()) == 1
                record(score, mass / 2, link, action, answers, prior, actual)
    assert probability == 1
    for score in totals.values():
        score["net"] = score["joint"] - COST * score["calls"]
        assert score["calls"] == sum(score[action] for action in CALLS)
        assert (
            score["joint"] == totals["none"]["joint"] + score["fixed"] - score["lost"]
        )
    return {p: {k: str(v) for k, v in row.items()} for p, row in totals.items()}


if __name__ == "__main__":
    rates = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))
    print(
        json.dumps(
            {"scores": {str(q): scores(q) for q in rates}}, sort_keys=True, indent=2
        )
    )
