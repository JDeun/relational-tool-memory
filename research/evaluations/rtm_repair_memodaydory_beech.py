"""BEECH. Integrate channel likelihoods at leaves of explicitly enumerated plans."""

import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import prod

SIGNS = (-1, 1)
CHOICES = tuple(product(SIGNS, repeat=2))
REPORTS = tuple(product(SIGNS, repeat=3))
ACTIONS = "UVPK"
CHANNELS = range(len(ACTIONS))
STOP = -1
EMPTY = (STOP, STOP, STOP)
COST = F(1, 64)
INITIAL = (F(7, 8), F(7, 8), F(15, 16))
RELIABILITY = (F(13, 16), F(13, 16), F(7, 8), F(15, 16))


def prob(seen, actual, reliability):
    return reliability if seen == actual else 1 - reliability


@lru_cache(None)
def initial(abc, x, y, r):
    """Joint mass of (ABC, X, Y, R), integrating the same fault in two reports."""
    total = F(0)
    for fault, prior in ((-1, F(3, 4)), (1, F(1, 4))):
        signals = (
            (x * fault, y, x * y * fault) if r < 0 else (x, y * fault, x * y * fault)
        )
        total += prior * prod(
            prob(q, s, p) for q, s, p in zip(abc, signals, INITIAL, strict=True)
        )
    return total / 8


@lru_cache(None)
def posterior_mass(abc, path):
    """Unnormalized mass. Only checks on this branch enter the likelihood."""
    table = []
    for x, y in CHOICES:
        total = F(0)
        for r in SIGNS:
            source = (x, y, x * y, r)
            total += initial(abc, x, y, r) * prod(
                prob(sign, source[action], RELIABILITY[action]) for action, sign in path
            )
        table.append(total)
    return tuple(table)


def decode(table):
    return max(zip(table, CHOICES, strict=True))[1]


def paths(plan):
    """A plan specifies the first check, then a choice for minus and for plus."""
    first, minus, plus = plan
    if first == STOP:
        yield ()
        return
    for obs, follow in ((-1, minus), (1, plus)):
        root = ((first, obs),)
        if follow == STOP:
            yield root
        else:
            for second in SIGNS:
                yield (*root, (follow, second))


def fixed_plans():
    for length in range(3):
        for subset in combinations(CHANNELS, length):
            if not subset:
                yield EMPTY
            else:
                follow = subset[1] if length == 2 else STOP
                yield subset[0], follow, follow


def decision_trees():
    yield EMPTY
    for first in CHANNELS:
        allowed = [STOP, *(i for i in CHANNELS if i != first)]
        for minus, plus in product(allowed, repeat=2):
            yield first, minus, plus


def score(abc, plan):
    totals = dict.fromkeys(("mass", "hit", "joint", "calls", *ACTIONS), F(0))
    for path in paths(plan):
        table = posterior_mass(abc, path)
        guess = decode(table)
        mass = sum(table)
        totals["mass"] += mass
        totals["calls"] += len(path) * mass
        for a, _ in path:
            totals[ACTIONS[a]] += mass
        for (x, y), p in zip(CHOICES, table, strict=True):
            hits = (x == guess[0]) + (y == guess[1]) + (x * y == guess[0] * guess[1])
            totals["hit"] += p * hits / 3
            if hits == 3:
                totals["joint"] += p
    totals["net"] = totals["joint"] - COST * totals["calls"]
    return totals


def combine(rows):
    result = {key: sum(r[key] for r in rows) for key in rows[0]}
    assert result.pop("mass") == 1
    assert result["calls"] == sum(result[key] for key in ACTIONS)
    assert 3 * result["hit"] == 1 + 2 * result["joint"]
    return result


def best(scores):
    # -1 orders stopping before any continuation. The first differing
    # action determines priority for a tie between fixed subsets too.
    return max(sorted(scores), key=lambda plan: scores[plan]["net"])


def name(plan):
    return "".join("." if i == STOP else ACTIONS[i] for i in plan)


def run():
    fixed = sorted(fixed_plans())
    all_trees = tuple(decision_trees())
    rows = {abc: {plan: score(abc, plan) for plan in all_trees} for abc in REPORTS}
    schedule = {plan: combine([rows[z][plan] for z in REPORTS]) for plan in fixed}
    winner = best(schedule)
    scores = {"none": schedule[EMPTY], "fixed": schedule[winner]}
    policies = {}
    for label, plans in (("context", fixed), ("adaptive", all_trees)):
        chosen = {abc: best({p: rows[abc][p] for p in plans}) for abc in REPORTS}
        scores[label] = combine([rows[abc][chosen[abc]] for abc in REPORTS])
        policies[label] = [{"abc": abc, "tree": name(chosen[abc])} for abc in REPORTS]
    return {
        "scores": scores,
        "policies": policies,
        "fixed": name(winner),
        "fixed_options": {name(k): v for k, v in schedule.items()},
        "trees": len(all_trees),
        "cost": COST,
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, default=str))
