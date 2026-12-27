"""QUETZAL. Value of tool checks before and after observing two noisy commands."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_fantail import choice
from rtm_repair_memodaydory_wryneck import COST, NOISE, cases, decide, observations

# Each meaning is uniform, so the observed signs and public flip rates form
# sixteen equiprobable configurations independent of the source and its probes.
READINGS = tuple(
    sign * (1 - 2 * rate) for sign, rate in product((-1, 1), (Q(1, 8), Q(3, 8)))
)
PAIRS = tuple(product(READINGS, repeat=2))


def branches(hidden, action, noise):
    """Joint masses for (check reply, source selecting A or B) given the record."""
    total = sum(row[-1] for row in hidden)
    a, b = defaultdict(Q), defaultdict(Q)
    for flip, error, now, mass in hidden:
        for reply, probability in observations(action, noise, flip, error, now):
            weight = mass * probability / (2 * total)
            a[reply] += weight * (1 - now)
            b[reply] += weight * (1 + now)
    assert sum(a.values()) + sum(b.values()) == 1
    return {reply: (a[reply], b[reply]) for reply in a}


def answer(path, first, second):
    """Use the entire posterior source mixture, not its most likely member."""
    success = Q(0)
    guesses = {}
    for reply, (a, b) in path.items():
        moment = a * first + b * second
        guesses[reply] = choice(moment)
        success += (a + b + guesses[reply] * moment) / 2
    return success, guesses


def plans(hidden, noise):
    values = {}
    before = {}
    for action, cost in COST.items():
        path = branches(hidden, action, noise)
        table = {pair: answer(path, *pair)[0] - cost for pair in PAIRS}
        values[action] = table
        # The policy awaiting both observations must choose one action now.
        # Only the final sign decision may depend on the subsequent readings.
        before[action] = sum(table.values()) / len(PAIRS)
    blind = max(COST, key=before.get)
    source = max(COST, key=lambda a: decide(hidden, a, noise)[0])
    return values, blind, source


def score(noise):
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Q)))
    for signs in product((-1, 1), repeat=5):
        hidden = tuple(cases(signs[:3], signs[3:]))
        mass = sum(row[-1] for row in hidden) / len(PAIRS)
        values, blind, source = plans(hidden, noise)
        for pair in PAIRS:
            group = "agree" if pair[0] * pair[1] > 0 else "disagree"
            adaptive = max(COST, key=lambda a: values[a][pair])
            actions = {a: a for a in COST}
            actions.update(after=adaptive, before=blind, source=source)
            for policy, action in actions.items():
                row = totals[group][policy]
                row[action] += mass
                row["cost"] += mass * COST[action]
                row["hit"] += mass * (values[action][pair] + COST[action])
    for group in ("agree", "disagree"):
        for policy, row in totals[group].items():
            assert sum(row[a] for a in COST) == Q(1, 2)
            row["net"] = row["hit"] - row["cost"]
            for field in row:
                totals["overall"][policy][field] += row[field]
                row[field] *= 2
    for policies in totals.values():
        assert policies["after"]["net"] == max(row["net"] for row in policies.values())
        for row in policies.values():
            assert sum(row[a] for a in COST) == 1
            assert row["cost"] == sum(row[a] * COST[a] for a in COST)
    assert totals["overall"]["before"]["net"] >= totals["overall"]["source"]["net"]
    return totals


def study():
    return {"noise": {str(noise): score(noise) for noise in NOISE}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
