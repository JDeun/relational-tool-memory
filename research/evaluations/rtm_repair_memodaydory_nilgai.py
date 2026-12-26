"""NILGAI. Replay frozen policies with explicit error signs and copy coins."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

SIGNS = (-1, 1)
ENVIRONMENTS = tuple(
    (Q(s * r, 16), Q(b, 16), mode)
    for s, (r, b, mode) in product(
        SIGNS, ((5, 13, "weak"), (13, 5, "request"), (13, 5, "case"))
    )
)
WEIGHTS = (2, 1, 1, 2, 1, 1)
LAWS = ("nominal", "always", "previous")
H = Q(48, 77)
COSTS = ("0", "1", "4")
CAPS = ("1", "2", "3", "4")
LIMIT = 8


def signs(mean):
    return tuple((s, (1 + s * mean) / Q(2)) for s in SIGNS)


def distribution(r, b, mode, law):
    """Sum the latent histories for every observable prefix of one case."""
    if mode not in ("weak", "request", "case") or law not in LAWS:
        raise ValueError("unknown environment or stress")
    h = Q(0) if mode == "weak" else Q(1) if law == "always" else H
    # In the previous-result stress both strong environments redraw the coin.
    sticky = mode == "case" and law == "nominal"
    table = {key: Q(0) for n in range(1, 5) for key in product(SIGNS, repeat=n)}

    def grow(e, key, mass, fixed=None):
        table[key] += mass
        if len(key) == 4:
            return
        coins = ((False, 1 - h), (True, h)) if fixed is None else ((fixed, Q(1)),)
        for copy, p in coins:
            if not p:
                continue
            carry = copy if sticky else None
            if copy:
                result = key[-1] if law == "previous" else key[0]
                grow(e, (*key, result), mass * p, carry)
            else:
                for f, w in signs(b):
                    grow(e, (*key, e * f), mass * p * w, carry)

    for e, p in signs(r):
        for f, w in signs(b):
            grow(e, (e * f,), p * w)
    for key in ((), *table):
        if len(key) < 4 and sum(table[(*key, s)] for s in SIGNS) != table.get(key, 1):
            raise ArithmeticError("lost or duplicated probability mass")
    return table


def leaves(tree, cap, cases=(), depth=0):
    if type(tree) is int and tree in (0, 1, -1):
        yield cases, tree
        return
    if depth >= LIMIT or not isinstance(tree, list) or len(tree) != 3:
        raise ValueError("invalid decision tree")
    for result, branch in zip(SIGNS, tree[1:], strict=True):
        if tree[0] == "X":
            nxt = (*cases, (result,))
        elif tree[0] == "Y" and cases and len(cases[-1]) < cap:
            nxt = (*cases[:-1], (*cases[-1], result))
        else:
            raise ValueError("invalid measurement")
        yield from leaves(branch, cap, nxt, depth + 1)


def replay(paths, table, r, fee):
    """Multiply joint case masses, never a case prefix by its longer prefix."""
    votes = {s: Q(0) for s in (0, 1, -1)}
    counts = [Q(0)] * 4
    reached = [Q(0)] * 4
    depth = [Q(0)] * (LIMIT + 1)
    for cases, decision in paths:
        mass = prod((table[case] for case in cases), start=Q(1))
        if not mass:
            continue
        votes[decision] += mass
        depth[sum(map(len, cases))] += mass
        for i in range(4):
            uses = sum(len(case) > i for case in cases)
            if uses:
                counts[i] += mass * uses
                reached[i] += mass
    if sum(votes.values()) != 1:
        raise ArithmeticError("invalid tree probability")
    reads = sum(counts)
    if reads != sum(i * mass for i, mass in enumerate(depth)):
        raise ArithmeticError("inconsistent measurement count")
    hit = Q(3, 4) * votes[0] + (1 + r) * votes[1] / 2 + (1 - r) * votes[-1] / 2
    return {
        "hit": hit,
        "net": hit - fee * reads,
        "reads": reads,
        "counts": counts,
        "reached": reached,
        "depth": depth,
        "fallback": votes[0],
        "trust": votes[1],
        "reverse": votes[-1],
    }


def average(values, weights=WEIGHTS):
    return sum(v * w for v, w in zip(values, weights, strict=True)) / Q(sum(weights))


def summarize(paths, tables, fee):
    rows = [
        replay(paths, w, r, fee)
        for (r, _, _), w in zip(ENVIRONMENTS, tables, strict=True)
    ]
    mean = {}
    for k, v in rows[0].items():
        if isinstance(v, list):
            mean[k] = [average(row[k][i] for row in rows) for i in range(len(v))]
        else:
            mean[k] = average(row[k] for row in rows)
    return {
        "mean": mean,
        "by_env": rows,
        "leaves": len(paths),
        "below_none": [i for i, row in enumerate(rows) if row["net"] < Q(3, 4)],
    }


def compare(left, right, metric="net"):
    gaps = [
        a[metric] - b[metric]
        for a, b in zip(left["by_env"], right["by_env"], strict=True)
    ]
    mean = average(gaps)
    total = sum(WEIGHTS)
    drop = [
        (mean * total - x * w) / (total - w) for x, w in zip(gaps, WEIGHTS, strict=True)
    ]
    return {
        "mean": mean,
        "min_drop": min(drop),
        "drop": drop,
        "by_env": gaps,
        "losses": [i for i, g in enumerate(gaps) if g < 0],
    }


def evaluate(argali):
    laws, margins, hit_margins = {}, {}, {}
    for law in LAWS:
        tables = [distribution(*env, law) for env in ENVIRONMENTS]
        laws[law], margins[law], hit_margins[law] = {}, {}, {}
        for cost in COSTS:
            scores = {}
            for cap in CAPS:
                plan = argali["plans"][cost][cap]
                paths = list(leaves(plan["tree"], int(cap)))
                row = summarize(paths, tables, Q(int(cost), 2048))
                if law == "nominal" and row["mean"]["net"] != Q(plan["net"]):
                    raise ArithmeticError(f"nominal mismatch for {cost} {cap}")
                scores[cap] = row
            laws[law][cost] = scores
            for metric, out in (("net", margins), ("hit", hit_margins)):
                out[law][cost] = {
                    cap: compare(scores["4"], scores[cap], metric) for cap in CAPS[:-1]
                }
    return {
        "environments": ENVIRONMENTS,
        "weights": WEIGHTS,
        "laws": laws,
        "margins": margins,
        "hit_margins": hit_margins,
    }


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), default=str))
