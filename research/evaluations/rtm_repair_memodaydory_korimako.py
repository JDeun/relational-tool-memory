"""KORIMAKO. Which information is worth reading before choosing a tool check?"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_quetzal import PAIRS, answer, branches
from rtm_repair_memodaydory_wryneck import COST, NOISE, cases

SCALES = (Q(1, 4), Q(1, 2), Q(1), Q(2))
# A signed posterior reading encodes the observed sign and the public flip
# probability. Its absolute value is one-to-one with that probability.
VISIBLE = {
    "before": lambda a, b: (),
    "first": lambda a, b: a,
    "rates": lambda a, b: (abs(a), abs(b)),
    "agreement": lambda a, b: a * b > 0,
    "agreement_rates": lambda a, b: (a * b > 0, abs(a), abs(b)),
    "after": lambda a, b: (a, b),
}


def partition(feature):
    groups = defaultdict(list)
    for pair in PAIRS:
        groups[feature(*pair)].append(pair)
    return tuple(tuple(cell) for cell in groups.values())


CELLS = {policy: partition(feature) for policy, feature in VISIBLE.items()}


def conditional_hits(hidden, noise):
    """Cache one table per visible record, reused for all prices and views."""
    hits = {}
    for action in COST:
        path = branches(hidden, action, noise)
        # Every final answer uses both readings regardless of when we chose.
        hits[action] = {pair: answer(path, *pair)[0] for pair in PAIRS}
    return hits


def average_hits(hits, cell):
    # At purchase time all unseen readings within this cell are equiprobable.
    return {a: sum(hits[a][pair] for pair in cell) / len(cell) for a in COST}


def select(averages, scale):
    return max(COST, key=lambda a: averages[a] - scale * COST[a])


def score(noise):
    totals = {scale: {policy: defaultdict(Q) for policy in VISIBLE} for scale in SCALES}
    for signs in product((-1, 1), repeat=5):
        hidden = tuple(cases(signs[:3], signs[3:]))
        mass = sum(row[-1] for row in hidden) / len(PAIRS)
        hits = conditional_hits(hidden, noise)
        for policy, cells in CELLS.items():
            for cell in cells:
                averages = average_hits(hits, cell)
                weight = mass * len(cell)
                for scale, policies in totals.items():
                    action = select(averages, scale)
                    row = policies[policy]
                    row[action] += weight
                    row["hit"] += weight * averages[action]
                    row["cost"] += weight * scale * COST[action]
    for scale, policies in totals.items():
        for row in policies.values():
            assert sum(row[a] for a in COST) == 1
            assert row["cost"] == scale * sum(row[a] * COST[a] for a in COST)
            row["net"] = row["hit"] - row["cost"]
        baseline = policies["before"]["net"]
        full = policies["after"]["net"]
        for row in policies.values():
            assert baseline <= row["net"] <= full
            row["gain_over_before"] = row["net"] - baseline
            row["loss_to_after"] = full - row["net"]
    return {str(scale): policies for scale, policies in totals.items()}


def study():
    return {"noise": {str(noise): score(noise) for noise in NOISE}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
