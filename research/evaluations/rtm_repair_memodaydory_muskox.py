"""MUSKOX. Score hidden-coin mixtures against fixed and request-level copying."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

SIGNS = (-1, 1)
FIXED_H = Q(8, 11)
GRID = (Q(0), Q(1, 4), Q(1, 2), FIXED_H, Q(3, 4), Q(1))
FALLBACK = Q(13, 16)
COSTS = ("0", "1", "4")
CAPS = ("1", "2", "3", "4")
WORLD = {"weak": (Q(3, 8), Q(7, 8)), "strong": (Q(7, 8), Q(3, 8))}


def signs(mean):
    return [(s, (1 + s * mean) / 2) for s in SIGNS]


def distribution(world, law, h):
    """Generate four results even if a frozen tree will stop early."""
    if law not in ("nominal", "request") or not 0 <= h <= 1:
        raise ValueError("invalid copy rule")
    r, b = WORLD[world]
    p = h if world == "strong" else Q(0)
    coins = ((True, p), (False, 1 - p))
    table = {key: Q(0) for key in product(SIGNS, repeat=4)}

    def branch(e, history, mass, shared=None):
        if len(history) == 4:
            table[history] += mass
            return
        for copy, weight in coins if shared is None else ((shared, Q(1)),):
            if not weight:
                continue
            keep = copy if law == "nominal" else None
            if copy:
                branch(e, (*history, history[0]), mass * weight, keep)
            else:
                for f, w in signs(b):
                    branch(e, (*history, e * f), mass * weight * w, keep)

    for e, pe in signs(r):
        for f, pf in signs(b):
            branch(e, (e * f,), pe * pf)
    if sum(table.values()) != 1:
        raise ArithmeticError("incomplete latent distribution")
    return table


def decide(tree, observations, cap):
    depth = 0
    while isinstance(tree, list):
        if len(tree) != 2 or depth >= cap:
            raise ValueError("invalid measurement tree")
        tree = tree[int(observations[depth] == 1)]
        depth += 1
    if type(tree) is not int or tree not in (0, 1):
        raise ValueError("invalid leaf")
    return depth, tree


def compile_mix(mix, cap, force=False):
    if not 1 <= cap <= 4 or force and cap != 4:
        raise ValueError("invalid cap")
    parts = [(Q(p), tree) for p, tree in mix]
    if (
        not 1 <= len(parts) <= 2
        or any(p < 0 for p, _ in parts)
        or sum(p for p, _ in parts) != 1
    ):
        raise ValueError("invalid mixture")
    policy = {}
    for key in product(SIGNS, repeat=4):
        trust, reads = Q(0), Q(0)
        for p, tree in parts:
            depth, action = decide(tree, key, cap)
            trust += p * action
            reads += p * (4 if force else depth)
        policy[key] = trust, reads
    return policy


def replay(table, policy, world, fee):
    trust, reads = Q(0), Q(0)
    for key, mass in table.items():
        vote, count = policy[key]
        trust += mass * vote
        reads += mass * count
    hit = (1 - trust) * FALLBACK + trust * (1 + WORLD[world][0]) / 2
    return {
        "trust": trust,
        "fallback": 1 - trust,
        "reads": reads,
        "hit": hit,
        "net": hit - fee * reads,
    }


def summarize(policy, tables, fee, nominal):
    points = {}
    for h, laws in tables.items():
        rows = {w: replay(laws[w], policy, w, fee) for w in WORLD}
        rows["mean"] = {k: (v + rows["weak"][k]) / 2 for k, v in rows["strong"].items()}
        points[str(h)] = rows
    scores = {k: row["mean"]["net"] for k, row in points.items()}
    if nominal:
        for key, score in scores.items():
            h = Q(key)
            if score != scores["0"] * (1 - h) + scores["1"] * h:
                raise ArithmeticError("non-affine per-case replay")
    worst = min(scores.values())
    return {
        "points": points,
        "worst": worst,
        "worst_h": [k for k, v in scores.items() if v == worst],
    }


def compare(scores):
    four = scores["4"]
    controls = ("none", "1", "2", "3", "force4", "fixed_4")
    worst = {}
    paired = {}
    for name in controls:
        ref = scores.get(name)
        worst[name] = four["worst"] - (FALLBACK if ref is None else ref["worst"])
        paired[name] = {
            h: row["mean"]["net"]
            - (FALLBACK if ref is None else ref["points"][h]["mean"]["net"])
            for h, row in four["points"].items()
        }
    required = controls[:4]
    return {
        "worst_gap": worst,
        "paired_gap": paired,
        "beats_short_worst": all(worst[k] > 0 for k in required),
        "beats_short_each": all(min(paired[k].values()) > 0 for k in required),
        "vs_fixed_worst": {
            cap: scores[cap]["worst"] - scores["fixed_" + cap]["worst"] for cap in CAPS
        },
    }


def evaluate(takin):
    plans = takin["plans"]
    forced = compile_mix(plans["0"]["4"]["mix"], 4, force=True)
    laws, margins = {}, {}
    for law in ("nominal", "request"):
        nominal = law == "nominal"
        laws[law], margins[law] = {}, {}
        for cost in COSTS:
            fee = Q(int(cost), 2048)
            cuts = {Q(plans[cost][c]["h"]) for c in CAPS}
            grid = sorted({Q(0), FIXED_H, Q(1)} | cuts) if nominal else GRID
            tables = {h: {w: distribution(w, law, h) for w in WORLD} for h in grid}
            scores = {"force4": summarize(forced, tables, fee, nominal)}
            for cap in CAPS:
                plan = plans[cost][cap]
                mixed = compile_mix(plan["mix"], int(cap))
                fixed = compile_mix([(1, plan["fixed"])], int(cap))
                scores[cap] = summarize(mixed, tables, fee, nominal)
                scores["fixed_" + cap] = summarize(fixed, tables, fee, nominal)
                if nominal:
                    points = scores[cap]["points"]
                    low = min(points[h]["mean"]["net"] for h in ("0", "1"))
                    at_cut = points[str(Q(plan["h"]))]["mean"]["net"]
                    if low != Q(plan["value"]) or low != at_cut:
                        raise ArithmeticError(f"guarantee mismatch for {cost} {cap}")
            laws[law][cost] = scores
            margins[law][cost] = compare(scores)
    return {"laws": laws, "margins": margins}


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), default=str))
