"""SILICA. Identify what a shared reversal can hide from adaptive controls.

At delta=1/2, W XOR reversal is independent of W and N. The natural cues
depend on N XOR W, which is independent of N. Every reachable observation
therefore leaves N fair. No policy, even randomized, can beat (G-H)/2 in
the worst case: this is the optimal gross gain there, and costs are positive.
Flipping without asking attains that bound for every delta.
"""

import json
from fractions import Fraction as Q
from itertools import product
from math import prod

G, H, PRICE = Q(1, 4), Q(1, 8), Q(1, 1024)
BITS = (0, 1)
DELTAS = tuple(Q(i, 4) for i in range(5))
CUES = tuple(product(BITS, repeat=3))
FEES = {"R": PRICE, "F": 3 * PRICE}
DEPTH = 3


def natural(cues, n, w):
    z = n ^ w
    return prod(
        Q(d - 1 if a == b else 1, d)
        for a, b, d in zip(cues, (z, z, 1 - z), (8, 4, 32), strict=True)
    )


def controls(path, orientation, copy):
    """A single orientation governs the entire path, including fresh requests."""
    first = None
    mass = Q(1)
    for action, bit in path:
        if action == "R":
            if first is None:
                first = bit
            elif copy:
                if first != bit:
                    return Q(0)
                continue
        elif action != "F":
            raise ValueError("unknown control")
        mass *= Q(7 if bit != orientation else 1, 8)
    return mass


def endpoints(cues, path):
    """Joint masses of cue, fixed action transcript and N at delta=0 and 1."""
    reported = [sum(controls(path, v, copy) for copy in BITS) / 2 for v in BITS]
    prior = [[natural(cues, n, w) / 4 for w in BITS] for n in BITS]
    return tuple(
        tuple(sum(prior[n][w] * reported[w ^ reversal] for w in BITS) for n in BITS)
        for reversal in BITS
    )


def interpolate(ends, delta):
    return tuple((1 - delta) * a + delta * b for a, b in zip(*ends, strict=True))


def tables():
    paths = [
        p
        for i in range(DEPTH + 1)
        for p in product(tuple(product(FEES, BITS)), repeat=i)
    ]
    data = {}
    for cue in CUES:
        for path in paths:
            ends = endpoints(cue, path)
            # Affinity in delta extends equality of endpoint masses to all deltas.
            if sum(ends[0]) != sum(ends[1]) or ends[0] != ends[1][::-1]:
                raise ArithmeticError("the reversal was observable")
            data[cue, path] = ends
    return data


def optimize(data, delta, limit=DEPTH):
    def visit(cue, path):
        zero, one = interpolate(data[cue, path], delta)
        gross = one * G - zero * H
        best = (max(Q(), gross), int(gross > 0))
        if len(path) < limit:
            for action, fee in FEES.items():
                sub = [visit(cue, path + ((action, b),)) for b in BITS]
                net = sum(v for v, _ in sub) - (zero + one) * fee
                if net > best[0]:
                    best = (net, (action, sub[0][1], sub[1][1]))
        return best

    chosen = [visit(cue, ()) for cue in CUES]
    return sum(v for v, _ in chosen), dict(
        zip(CUES, (tree for _, tree in chosen), strict=True)
    )


def score(data, delta, policy):
    stats = dict.fromkeys(("R", "F", "flip", "error", "fix", "lose", "total"), Q())

    def play(cue, path, node):
        zero, one = interpolate(data[cue, path], delta)
        if isinstance(node, tuple):
            action, *children = node
            stats[action] += zero + one
            for bit, child in enumerate(children):
                play(cue, path + ((action, bit),), child)
        else:
            stats["total"] += zero + one
            stats["error"] += zero if node else one
            if node:
                stats["flip"] += zero + one
                stats["fix"] += (zero * (1 - H) + one * (1 + G)) / 2
                stats["lose"] += (zero * (1 + H) + one * (1 - G)) / 2

    for cue in CUES:
        play(cue, (), policy[cue])
    if stats.pop("total") != 1:
        raise ArithmeticError("incomplete action tree")
    gain = stats["fix"] - stats["lose"]
    stats["hit"] = Q(1, 2) + (H - G) / 4 + gain
    stats["net"] = gain - sum(stats[k] * fee for k, fee in FEES.items())
    return stats


def study():
    data = tables()
    fixed = optimize(data, Q())[1]
    blind = optimize(data, Q(), 0)[1]
    robust = dict.fromkeys(CUES, 1)
    upper = optimize(data, Q(1, 2))[0]
    rows = []
    for delta in DELTAS:
        best, aware = optimize(data, delta)
        plans = {"fixed": fixed, "aware": aware, "blind": blind, "robust": robust}
        row = {k: score(data, delta, policy) for k, policy in plans.items()}
        if row["aware"]["net"] != best or row["robust"]["net"] != upper:
            raise ArithmeticError("policy replay or worst-case gap")
        rows.append({"delta": delta, **row})
    return {"paths": len(data), "identical": True, "minimax_net": upper, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
