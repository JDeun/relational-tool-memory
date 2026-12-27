"""WRYNECK. Choose a single observation for predicting the next tool outcome."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_fantail import MEANS, choice, likelihood, toggle

# Iteration order gives the tie breaker, with stop first.
COST = {
    "stop": Q(0),
    "correction": Q(1, 128),
    "reversal": Q(2, 128),
    "sample": Q(4, 128),
}
NOISE = (Q(0), Q(1, 8), Q(1, 4), Q(1, 2))


def cases(record, current):
    """Joint masses of the visible record and hidden cases, before a check."""
    for mean, flip, error in product(MEANS, (False, True), (False, True)):
        now = -mean if flip else mean
        clean = toggle(record) if error else record
        prior = (Q(1, 4) if flip else Q(3, 4)) / (2 * len(MEANS))
        mass = prior * likelihood(mean, clean) * likelihood(now, current)
        yield flip, error, now, mass


def observations(action, noise, flip, error, now):
    """A fresh sample is independent of the held-out sign given the current mean."""
    if action == "stop":
        return ((None, Q(1)),)
    if action == "sample":
        positive = (1 + now) / 2
    else:
        truth = {"reversal": flip, "correction": error}[action]
        positive = 1 - noise if truth else noise
    return ((-1, 1 - positive), (1, positive))


def decide(hidden, action, noise):
    """Return the net utility given this record and a sign for each possible reply."""
    moments = defaultdict(Q)
    total = Q(0)
    for flip, error, now, mass in hidden:
        total += mass
        for reply, prob in observations(action, noise, flip, error, now):
            moments[reply] += mass * prob * now
    # Summing the larger of the positive and negative masses after each reply.
    success = (1 + sum(abs(v) for v in moments.values()) / total) / 2
    return success - COST[action], {r: choice(v) for r, v in moments.items()}


def score(noise):
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Q)))
    expected = defaultdict(Q)
    for signs in product((-1, 1), repeat=5):
        hidden = tuple(cases(signs[:3], signs[3:]))
        plans = {a: decide(hidden, a, noise) for a in COST}
        best = max(COST, key=lambda a: plans[a][0])
        baseline = plans["stop"][1][None]
        # The first decision uses the visible sequence alone. Only scoring
        # branches on the hidden state, including for the adaptive policy.
        for policy in (*COST, "adaptive"):
            action = best if policy == "adaptive" else policy
            value, predictions = plans[action]
            for flip, error, now, mass in hidden:
                expected[policy] += mass * value
                stratum = ("reversed" if flip else "stable") + (
                    "_true" if error else "_false"
                )
                for reply, prob in observations(action, noise, flip, error, now):
                    weight = mass * prob
                    guess = predictions[reply]
                    success = (1 + now * guess) / 2
                    for key in ("overall", stratum):
                        row = totals[key][policy]
                        row["mass"] += weight
                        row["hit"] += weight * success
                        row["cost"] += weight * COST[action]
                        row[action] += weight
                        if guess != baseline:
                            row["fixed"] += weight * success
                            row["lost"] += weight * (1 - success)
    for key, policies in totals.items():
        for policy, row in policies.items():
            mass = row.pop("mass")
            assert mass == (
                1 if key == "overall" else Q(1 if key.startswith("reversed") else 3, 8)
            )
            for field in ("hit", "cost", "fixed", "lost", *COST):
                row[field] /= mass
            row["net"] = row["hit"] - row["cost"]
            assert sum(row[a] for a in COST) == 1
            assert row["hit"] - policies["stop"]["hit"] == row["fixed"] - row["lost"]
            if key == "overall":
                assert row["net"] == expected[policy]
    assert expected["adaptive"] == max(expected.values())
    return totals


def study():
    return {"noise": {str(noise): score(noise) for noise in NOISE}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
