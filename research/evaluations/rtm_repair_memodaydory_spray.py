"""SPRAY. Exact value of sequential context audits for future tools."""

import json
from fractions import Fraction as Q
from typing import NamedTuple

import rtm_repair_memodaydory_keelson as k

PRIOR = k.sk.GRID
SHIFTS = (Q(0), Q(1, 4), Q(1, 2))
BUDGETS = (1, 32, 256, 1024)
COST = Q(1, 32)


def deploy(weights, shift):
    """Joint mass of training count and deployed p; shift sampled once per context."""
    return tuple(
        ((1 - shift) * a + shift * b) / 3
        for a, b in zip(weights, reversed(weights), strict=True)
    )


def mean(weights):
    return sum(p * w for p, w in zip(PRIOR, weights, strict=True)) / sum(weights)


def branches(weights):
    """No mismatch, then mismatch, on a fresh independent tool."""
    yes = tuple(w * k.sk.mismatch(p, 3) for p, w in zip(PRIOR, weights, strict=True))
    return tuple(w - y for w, y in zip(weights, yes, strict=True)), yes


def tree(weights):
    out = {"": weights}
    for key in ("", "0", "1"):
        out[key + "0"], out[key + "1"] = branches(out[key])
    return out


class Payoff(NamedTuple):
    net: Q
    context: Q
    downstream: Q
    depths: tuple


def stop(weights, depth, requests, curve, pred=None):
    mass = sum(weights)
    true = mean(weights)
    net, rate = k.score(curve, true if pred is None else pred, true)
    return Payoff(
        mass * (requests * net - depth * COST),
        mass * depth,
        mass * requests * rate,
        tuple(mass if depth == i else Q(0) for i in range(3)),
    )


def plus(x, y):
    return Payoff(
        x.net + y.net,
        x.context + y.context,
        x.downstream + y.downstream,
        tuple(a + b for a, b in zip(x.depths, y.depths, strict=True)),
    )


def decide(stops):
    """Past costs are in each payoff, with all values weighted by path mass."""
    best = {}
    action = {}
    for path in sorted(stops, key=len, reverse=True):
        here = stops[path]
        if len(path) == 2:
            best[path] = here
        else:
            more = plus(best[path + "0"], best[path + "1"])
            action[path] = more.net > here.net
            best[path] = more if action[path] else here
    once = plus(stops["0"], stops["1"])
    twice = plus(plus(stops["00"], stops["01"]), plus(stops["10"], stops["11"]))
    return {
        "none": stops[""],
        "once": once,
        "twice": twice,
        "adaptive": best[""],
    }, action


def ranges(counts):
    result = []
    for j in counts:
        if result and result[-1][1] + 1 == j:
            result[-1][1] = j
        else:
            result.append([j, j])
    return result


def evaluate(shift, requests, trees, curve):
    totals = {}
    decisions = {"": [], "0": [], "1": []}
    for j, (bank, previous) in enumerate(trees):
        pay = {
            path: stop(mass, len(path), requests, curve) for path, mass in bank.items()
        }
        strategies, actions = decide(pay)
        strategies["stale"] = stop(bank[""], 0, requests, curve, previous)
        strategies["neutral"] = stop(bank[""], 0, requests, curve, k.HALF)
        for key, value in strategies.items():
            totals[key] = plus(totals[key], value) if key in totals else value
        if actions[""]:
            decisions[""].append(j)
            for path in ("0", "1"):
                if actions[path]:
                    decisions[path].append(j)
    for val in totals.values():
        if sum(val.depths) != 1 or val.context != val.depths[1] + 2 * val.depths[2]:
            raise ArithmeticError("Stopping times")
    best = max(("none", "once", "twice"), key=lambda key: totals[key].net)
    gain = totals["adaptive"].net - totals[best].net
    if gain < 0 or totals["none"].net < max(totals["stale"].net, totals["neutral"].net):
        raise ArithmeticError("Bayes policy bound")
    return {
        "shift": shift,
        "requests": requests,
        "net": {key: val.net for key, val in totals.items()},
        "contextChecks": {key: val.context for key, val in totals.items()},
        "futureChecks": {key: val.downstream for key, val in totals.items()},
        "adaptiveStop": totals["adaptive"].depths,
        "auditRanges": {
            "first" if not key else "againAfter" + key: ranges(js)
            for key, js in decisions.items()
        },
        "bestFixed": best,
        "gain": gain,
    }


def run():
    data = list(k.update(12))
    trees = {
        s: [(tree(deploy(weights, s)), post) for weights, post, _ in data]
        for s in SHIFTS
    }
    points = {k.HALF}
    for cases in trees.values():
        for bank, previous in cases:
            points.add(previous)
            points.update(mean(w) for w in bank.values())
    curve = k.values(sorted(points))
    return {
        "experiment": "SPRAY",
        "train": 12,
        "queries": len(curve),
        "units": "Total expected net and counts across the full horizon. Historical checks are sunk.",
        "none": "No new context checks, shift-aware posterior",
        "stale": "No new context checks, keeps old posterior unchanged",
        "ranges": "Inclusive past mismatch counts. Second audit ranges require the first audit. 1 means mismatch.",
        "rows": [evaluate(s, n, trees[s], curve) for s in SHIFTS for n in BUDGETS],
    }


if __name__ == "__main__":
    print(json.dumps(run(), default=str, sort_keys=True, separators=(",", ":")))
