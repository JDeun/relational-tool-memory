"""SABREWING. Separate the first possible answer change from paid calibration."""

import json
from math import comb

import rtm_repair_memodaydory_rosefinch as r

LIMITS = (24, 64)
HORIZONS = (64, 512, 4096)


def critical_odds():
    """A negative answer requires odds * delta_I + delta_II > 0."""
    for a, b in r.PAIRS:
        if (a, b) != (-1, -1):
            assert all(
                neg <= pos
                for neg, pos in zip(r.joint(a, b, -1), r.joint(a, b, 1), strict=True)
            )
    left, right = (
        neg - pos
        for neg, pos in zip(r.joint(-1, -1, -1), r.joint(-1, -1, 1), strict=True)
    )
    assert left > 0 > right
    return -right / left


def first_crossing(prior_odds, multiplier, threshold):
    """Equality still favors positive. Avoid logs near a boundary."""
    assert prior_odds > 0 and multiplier > 1
    n = 0
    while prior_odds <= threshold:
        prior_odds *= multiplier
        n += 1
    return n


def boundary():
    limit = critical_odds()
    first, second = r.DISAGREE
    agree, dissent = (1 - first) / (1 - second), first / second
    initial = r.WORLD_I / (1 - r.WORLD_I)
    assert dissent < 1 < agree and initial <= limit
    n = first_crossing(initial, agree, limit)
    # Every ordering with the same count of dissents has the same posterior.
    states = histories = 0
    for k in range(n):
        for d in range(k + 1):
            p = r.posterior(k, d)
            assert p / (1 - p) == initial * agree ** (k - d) * dissent**d
            assert all(r.decide(p, a, b) == 1 for a, b in r.PAIRS)
            states += 1
            histories += comb(k, d)
    assert histories == 2**n - 1
    assert r.decide(r.posterior(n, 0), -1, -1) == -1
    return {
        "critical_odds": limit,
        "agree_factor": agree,
        "dissent_factor": dissent,
        "minimum": n,
        "previous_odds": initial * agree ** (n - 1),
        "crossing_odds": initial * agree**n,
        "earlier_states": states,
        "earlier_histories": histories,
    }


def compare(horizon, price, limit):
    row = r.compare(horizon, price, limit)
    # Keep only the best fixed count; all counts are evaluated by r.compare.
    del row["fixed_net"]
    optimal = row["adaptive"]
    # A deterministic policy either stops immediately or pays at least once.
    assert optimal["tests"] == 0 or 1 <= optimal["tests"] <= limit
    buys = optimal["tests"] > 0
    assert buys == (optimal["net"] > row["never"]["net"])
    return {**row, "buy_first": buys}


def study():
    crossing = boundary()
    budgets = {}
    purchases = []
    for limit in LIMITS:
        by_price = budgets[str(limit)] = {}
        for price in r.PRICES:
            rows = by_price[str(price)] = {}
            for horizon in HORIZONS:
                row = rows[str(horizon)] = compare(horizon, price, limit)
                if row["buy_first"]:
                    purchases.append([limit, str(price), horizon])
    return {
        "boundary": crossing,
        "budgets": budgets,
        "purchases": purchases,
        "longest_only": {h for _, _, h in purchases} == {max(HORIZONS)},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
