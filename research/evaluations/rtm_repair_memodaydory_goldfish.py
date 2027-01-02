"""GOLDFISH. Discover a conditional prior from pairs of randomized outcomes."""

import json
from collections import Counter
from itertools import product
from math import exp, fsum, log
from random import Random
from typing import NamedTuple

PAIRS = ((1, 1), (-1, -1), (1, -1), (-1, 1))
SOURCE = (11, 3, 1, 1)
WORLDS = {"stable": SOURCE, "reverse": (3, 11, 1, 1), "swap": (1, 1, 11, 3)}
BASE = tuple(2202001 + 10 * j for j in range(16))
FEES = (1, 8)
UNIFORM = (0.25,) * 4


def audit(seeds):
    blocks = [{k: b + j for j, k in enumerate(("old", *WORLDS))} for b in seeds]
    flat = [v for r in blocks for v in r.values()]
    if len(flat) != len(set(flat)) or not all(2202001 <= v <= 2202999 for v in flat):
        raise ValueError("overlap or out of range")
    return blocks


def draw(rng, weights):
    m = rng.randrange(sum(weights))
    for pair, count in zip(PAIRS, weights, strict=True):
        if m < count:
            return pair
        m -= count
    raise ArithmeticError


def sign(rng):
    return rng.choice((-1, 1))


def check(rng, target):
    b = sign(rng)
    return b, b * target * (-1 if rng.randrange(8) == 0 else 1)


def source(seed, n=64, weights=SOURCE):
    rng = Random(seed)
    return [tuple(check(rng, t) for t in draw(rng, weights)) for _ in range(n)]


def normalize(values):
    z = fsum(values)
    if z <= 0:
        raise ValueError("empty mass")
    return tuple(v / z for v in values)


def fit(rows):
    counts = Counter(tuple(b * d for b, d in event) for event in rows)
    p = UNIFORM
    for _ in range(32):
        pseudo = [1.0] * 4
        for obs, n in counts.items():
            raw = [
                v * 7 ** ((a == obs[0]) + (b == obs[1]))
                for (a, b), v in zip(PAIRS, p, strict=True)
            ]
            for i, w in enumerate(normalize(raw)):
                pseudo[i] += n * w
        p = normalize(pseudo)
    return p


def priors(p):
    marginal = [
        [fsum(v for q, v in zip(PAIRS, p, strict=True) if q[i] == z) for z in (-1, 1)]
        for i in (0, 1)
    ]
    independent = tuple(
        marginal[0][int(a == 1)] * marginal[1][int(b == 1)] for a, b in PAIRS
    )
    return {
        "stale": p,
        "uniform": UNIFORM,
        "independent": independent,
        "joint": p,
        "symmetric": tuple((v + p[i ^ 1]) / 2 for i, v in enumerate(p)),
        "shrink": tuple((v + 0.25) / 2 for v in p),
    }


def fields(p):
    return tuple(
        fsum(log(v) * t for v, t in zip(p, col, strict=True)) / 4
        for col in zip(*[(a, b, a * b) for a, b in PAIRS], strict=True)
    )


def recover(f):
    h, k, j = f
    return normalize([exp(a * h + b * k + a * b * j) for a, b in PAIRS])


def update(p, i, z):
    weights = [v * (7 if q[i] == z else 1) for q, v in zip(PAIRS, p, strict=True)]
    return fsum(weights) / 8, normalize(weights)


def audit_fields(p, depth=3):
    def visit(table, f, k):
        error = max(abs(u - v) for u, v in zip(table, recover(f), strict=True))
        if error > 1e-12:
            raise ArithmeticError("log representation")
        total = 1
        if k:
            for i, z in product((0, 1), (-1, 1)):
                g = list(f)
                g[i] += z * log(7) / 2
                count, e = visit(update(table, i, z)[1], g, k - 1)
                total += count
                error = max(error, e)
        return total, error

    return visit(p, fields(p), depth)


class Plan(NamedTuple):
    value: float
    signs: tuple
    probe: int = -1
    children: tuple = ()


def solve(p, fee, left):
    pos = [p[0] + p[2], p[0] + p[3]]
    above = tuple(1 if v >= 0.5 - 1e-13 else -1 for v in pos)
    best = Plan(fsum(max(v, 1 - v) for v in pos) / 2, above)
    if left:
        for i in (0, 1):
            branch = [update(p, i, z) for z in (-1, 1)]
            kids = tuple(solve(v, fee, left - 1) for _, v in branch)
            value = (
                fsum(w * c.value for (w, _), c in zip(branch, kids, strict=True))
                - fee / 64
            )
            if value > best.value + 1e-13:
                best = Plan(value, above, i, kids)
    return best


class Device(NamedTuple):
    latent: tuple
    bills: tuple
    x: int
    w: int


def target(seed, weights, n=256):
    rng = Random(seed)
    for _ in range(n):
        pair = draw(rng, weights)
        bills = tuple(tuple(check(rng, t) for _ in range(3)) for t in pair)
        yield Device(pair, bills, sign(rng), sign(rng))


def act(plan, ask):
    while plan.probe != -1:
        b, d = ask(plan.probe)
        plan = plan.children[int(b * d > 0)]
    return plan.signs


def evaluate(plan, dev):
    count = [0, 0]

    def ask(i):
        b, d = dev.bills[i][count[i]]
        count[i] += 1
        return b, d

    signs = act(plan, ask)
    k = int(dev.x != dev.w)
    hit = int(dev.x * signs[k] == dev.x * dev.latent[k])
    return hit, sum(count)


def grade(trials, ref, fee):
    hits = sum(t[0] for t in trials)
    cost = sum(t[1] for t in trials)
    fixed = sum(h > r for (h, _), (r, _) in zip(trials, ref, strict=True))
    lost = sum(h < r for (h, _), (r, _) in zip(trials, ref, strict=True))
    return {
        "hits": hits,
        "bought": cost,
        "net64": 64 * hits - fee * cost,
        "fixed": fixed,
        "lost": lost,
    }


def effect(a, b, metric):
    gaps = [i[metric] - j[metric] for i, j in zip(a, b, strict=True)]
    total = sum(gaps)
    return {
        "delta": total,
        "loo_min": total - max(gaps),
        "loo_max": total - min(gaps),
        "positive": sum(d > 0 for d in gaps),
        "negative": sum(d < 0 for d in gaps),
        "per_group": gaps,
    }


def study(blocks):
    banks = [fit(source(row["old"])) for row in blocks]
    checks = [audit_fields(p) for p in banks]
    out = {}
    for fee in FEES:
        plans = [
            {k: solve(v, fee, 0 if k == "stale" else 3) for k, v in priors(p).items()}
            for p in banks
        ]
        for name, weights in WORLDS.items():
            batch = {k: [] for k in plans[0]}
            for row, trees in zip(blocks, plans, strict=True):
                events = list(target(row[name], weights))
                seen = {k: [evaluate(t, d) for d in events] for k, t in trees.items()}
                for k, v in seen.items():
                    batch[k].append(grade(v, seen["uniform"], fee))
            result = {}
            for k, rows in batch.items():
                result[k] = {m: sum(t[m] for t in rows) for m in rows[0]}
                result[k]["vs_uniform"] = effect(rows, batch["uniform"], "net64")
            result["joint_vs_independent"] = {
                m: effect(batch["joint"], batch["independent"], m)
                for m in ("hits", "net64")
            }
            out[f"{name}_{fee}"] = result
    return {
        "groups": blocks,
        "fit": banks,
        "cases": out,
        "paths": sum(n for n, _ in checks),
        "max_abs": max(e for _, e in checks),
        "units": "World labels only used for evaluation. One block = 64 former paired devices plus 256 new per world. Every check costs fee/64. Same purchases can be paired, never transferred between arms. Only block deletions across independent banks. Bellman ties within 1e-13.",
    }


if __name__ == "__main__":
    print(json.dumps(study(audit(BASE)), sort_keys=True, allow_nan=False))
