"""LORIKEET. Exact screens for deciding whether a paid check can change a sign."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_fantail import choice
from rtm_repair_memodaydory_quetzal import PAIRS, answer, branches
from rtm_repair_memodaydory_wryneck import COST, NOISE, cases

SCALES = (Q(1, 4), Q(1), Q(4))
PAID = tuple(a for a in COST if a != "stop")


def posterior_range(path):
    """Use only possible replies, before observing the two commands."""
    probs = [b / (a + b) for a, b in path.values() if a + b]
    return min(probs), max(probs)


def can_change(bounds, u, v):
    # A zero endpoint is a positive decision, even when the opposite endpoint
    # is negative. Keeping such an action costs work but cannot lose utility.
    lo, hi = bounds
    return choice(u + lo * (v - u)) != choice(u + hi * (v - u))


def perfect_gain(p, u, v):
    """Improvement if a check could reveal the source without error."""
    return ((1 - p) * abs(u) + p * abs(v) - abs((1 - p) * u + p * v)) / 2


def screen(p, bounds, u, v, scale):
    candidates = PAID if choice(u) != choice(v) else ()
    reachable = tuple(a for a in candidates if can_change(bounds[a], u, v))
    if not reachable:
        return candidates, reachable, ()
    gain = perfect_gain(p, u, v)
    affordable = tuple(a for a in reachable if gain > scale * COST[a])
    return candidates, reachable, affordable


def choose(paths, actions, u, v, scale):
    net = {}
    for action in ("stop", *actions):
        success, _ = answer(paths[action], u, v)
        net[action] = success - scale * COST[action]
    selected = max(net, key=net.get)
    return selected, net[selected]


def score(noise):
    totals = {scale: defaultdict(Q) for scale in SCALES}
    for signs in product((-1, 1), repeat=5):
        hidden = tuple(cases(signs[:3], signs[3:]))
        weight = sum(row[-1] for row in hidden) / len(PAIRS)
        paths = {a: branches(hidden, a, noise) for a in COST}
        p = paths["stop"][None][1]
        bounds = {a: posterior_range(paths[a]) for a in PAID}
        for a, (lower, upper) in bounds.items():
            assert lower <= p <= upper and sum(b for _, b in paths[a].values()) == p
        for u, v in PAIRS:
            for scale, row in totals.items():
                candidates, reachable, kept = screen(p, bounds, u, v, scale)
                action, net = choose(paths, kept, u, v, scale)
                reference, full_net = choose(paths, PAID, u, v, scale)
                cost = scale * COST[action]
                row["full"] += weight * len(PAID)
                row["after_sign"] += weight * len(candidates)
                row["after_range"] += weight * len(reachable)
                row["after_price"] += weight * len(kept)
                row["action_difference"] += weight * (action != reference)
                row["net_difference"] += weight * (net - full_net)
                row["check_rate"] += weight * (action != "stop")
                row[action] += weight
                row["net"] += weight * net
                row["hit"] += weight * (net + cost)
                row["cost"] += weight * cost
    for row in totals.values():
        assert sum(row[a] for a in COST) == 1
        assert row["check_rate"] == 1 - row["stop"]
        assert row["hit"] - row["cost"] == row["net"]
        assert row["action_difference"] == row["net_difference"] == 0
    return {str(scale): row for scale, row in totals.items()}


def study():
    return {"noise": {str(noise): score(noise) for noise in NOISE}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
