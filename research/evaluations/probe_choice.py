"""Exact micro-world check for docs/probe-choice.md, independent of model scores."""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product


def call(mapping, blocked, context, route):
    return int(route == mapping and (context or not blocked))


def posterior(log, p):
    """Condition a four-world prior on seeing the first failure."""
    worlds = {}
    for m, b in product((0, 1), repeat=2):
        w = (p if m == log else 1 - p) / 2
        if w and not call(m, b, 0, log):
            worlds[m, b] = w
    z = sum(worlds.values())
    return {k: v / z for k, v in worlds.items()}


def trees(available):
    yield 0
    yield 1
    for action in available:
        options = tuple(trees(tuple(k for k in available if k != action)))
        for fail, success in product(options, repeat=2):
            yield action, fail, success


def execute(tree, m, b, log, n, costs):
    cost = F(0)
    history = []
    while isinstance(tree, tuple):
        name, fail, success = tree
        assert name not in [x[0] for x in history]
        context, route = (0, 1 - log) if name == "X" else (1, log)
        observation = call(m, b, context, route)
        cost += costs[name]
        history.append((name, observation))
        tree = success if observation else fail
    return n * call(m, b, 1, tree) - cost, tree, history


def exhaustive(p, n, x, y, log):
    worlds = posterior(log, p)
    plans = []
    for tree in trees(("X", "Y")):
        traces = []
        expected = F(0)
        for (m, b), w in worlds.items():
            net, answer, steps = execute(tree, m, b, log, n, {"X": x, "Y": y})
            expected += w * net
            traces.append([m, b, str(w), steps, answer, str(net)])
        plans.append((expected, traces))
    assert len(plans) == 74
    # Emit one best reachable policy trace, with all ties still counted.
    best, trace = max(plans, key=lambda row: row[0])
    return best, trace, sum(v == best for v, _ in plans)


def closed(p, n, x, y):
    q = p / (2 - p)
    r = (1 - p) / (2 - p)
    return {
        "stop": n * max(q, 1 - q),
        "X": n / (2 - p) - x,
        "Y": n - y,
        "adaptive": n - x - (1 - r) * y,
    }


def audit():
    counts = Counter()
    rows = []
    for p, n, x, y in product(
        (F(1, 2), F(3, 4), F(1)), (1, 4), (F(1, 16), F(1, 4)), (F(1, 4), F(1, 2), F(1))
    ):
        nets = closed(p, n, x, y)
        best = max(nets.values())
        winners = [k for k, v in nets.items() if v == best]
        counts[winners[0] if len(winners) == 1 else "tie"] += 1
        traces = []
        for log in (0, 1):
            observed, trace, ntied = exhaustive(p, n, x, y, log)
            if observed != best:
                raise ArithmeticError((p, n, x, y, observed, best))
            traces.append({"log": log, "worlds": trace, "optimal_trees": ntied})
        gain = best - max(nets[k] for k in ("stop", "X", "Y"))
        rows.append(
            {
                "p": str(p),
                "N": n,
                "X": str(x),
                "Y": str(y),
                "net": {k: str(v) for k, v in nets.items()},
                "winners": winners,
                "two_stage_gain": str(gain),
                "traces": traces,
            }
        )
    return {"best": dict(counts), "conditions": rows}


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))
