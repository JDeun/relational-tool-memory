"""REDGROUSE. Calibrate two nuisance parameters and choose one of two audits."""

import json
from functools import cache
from itertools import product
from math import fsum, log
from random import Random

SEEDS = range(38501001, 38501013)
H = (1 / 16, 3 / 16, 3 / 8)
R = (0.0, 0.5, 0.75)
GRID = list(product(H, R))
MASKS = ("111111", "011011")
START = (1.0, 0.0, 0.0, 0.0)
SIG = (-1, 1)
M = (0.75, 0.0, -0.75, 0.75)
K = (0.5, 0.5, 0.5, -0.5)
EVENTS = list(product(SIG, repeat=3))


def transition(p, h):
    a, b, c, d = p
    w = a * h / 3
    return a * (1 - h), b + w, c + w, d + w


@cache
def likelihood(rho, y, action, z, e):
    if action == "Z":
        channel = rho * (z == y) + (1 - rho) * (1 + 0.875 * z * e) / 2
    elif action == "W":
        channel = (1 + 0.5 * z * e) / 2
    else:
        channel = 1.0
    return tuple(channel * (1 + M[j] * e) * (1 + K[j] * e * y) / 4 for j in range(4))


def emit(p, rho, y, action, z):
    lo = likelihood(rho, y, action, z, -1)
    hi = likelihood(rho, y, action, z, 1)
    a, b, c, d = p
    neg = a * lo[0] + b * lo[1] + c * lo[2] + d * lo[3]
    pos = a * hi[0] + b * hi[1] + c * hi[2] + d * hi[3]
    return (
        (
            a * (lo[0] + hi[0]),
            b * (lo[1] + hi[1]),
            c * (lo[2] + hi[2]),
            d * (lo[3] + hi[3]),
        ),
        neg,
        pos,
    )


def calibration(model):
    h, rho = model
    prior = transition(START, h)
    return [
        sum(a * b for a, b in zip(prior, likelihood(rho, y, "Z", z, e), strict=True))
        for e, y, z in EVENTS
    ]


def estimate(data):
    counts = [data.count(i) for i in range(8)]

    def score(m):
        return fsum(a * log(b) for a, b in zip(counts, calibration(m), strict=True))

    return max(GRID, key=score)


def plan(model, mask, allow=("Z", "W"), schedule=None):
    h, rho = model

    def node(t, p, used):
        if t == len(mask):
            return 0.0, None
        if used:
            options = ("-",)
        elif schedule:
            options = (schedule[1] if t == schedule[0] else "-",)
        elif t == len(mask) - 1:
            options = allow
        else:
            options = ("-", *allow)
        total = 0.0
        rule = {}
        for y in SIG:
            best = -1.0
            for a in options:
                value = 0.0
                children = {}
                for z in SIG if a != "-" else (0,):
                    q, neg, pos = emit(p, rho, y, a, z)
                    future, tree = node(t + 1, transition(q, h), used or a != "-")
                    value += future + (max(neg, pos) if mask[t] == "1" else neg + pos)
                    children[z] = (int(pos > neg), tree)
                if value > best + 1e-14 * sum(p):
                    best = value
                    rule[y] = (a, children)
            total += best
        return total, rule

    return node(0, START, False)


def replay(truth, mask, tree):
    h, rho = truth
    loc = {"Z": [0.0] * len(mask), "W": [0.0] * len(mask)}

    def go(t, p, node):
        if t == len(mask):
            return 0.0
        ok = 0.0
        for y in SIG:
            a, children = node[y]
            for z, (sign, sub) in children.items():
                q, neg, pos = emit(p, rho, y, a, z)
                if a != "-":
                    loc[a][t] += neg + pos
                ok += (pos if sign else neg) if mask[t] == "1" else (neg + pos)
                ok += go(t + 1, transition(q, h), sub)
        return ok

    correct = go(0, START, tree)
    assert abs(sum(map(sum, loc.values())) - 1) < 1e-11
    return correct, loc


def strategies(model, mask):
    value, tree = plan(model, mask)
    checks = [
        (plan(model, mask, schedule=(i, k)), i, k)
        for i in range(len(mask))
        for k in ("Z", "W")
    ]
    (hit, fixed), i, k = max(checks, key=lambda x: x[0][0])
    rule = {
        "smart": tree,
        "fixed": fixed,
        "Z": plan(model, mask, ("Z",))[1],
        "W": plan(model, mask, ("W",))[1],
        "blind": plan((model[0], 0.0), mask)[1],
    }
    for name, expected in (("smart", value), ("fixed", hit)):
        assert abs(replay(model, mask, rule[name])[0] - expected) < 1e-11
    return rule, [i + 1, k]


def study(seeds=SEEDS):
    samples = {}
    for seed in seeds:
        rng = Random(seed)
        for m in GRID:
            data = rng.choices(range(8), weights=calibration(m), k=512)
            samples[seed, m] = {n: estimate(data[:n]) for n in (32, 512)}
    fits = {str(n): sum(v[n] == m for (_, m), v in samples.items()) for n in (32, 512)}
    out = []
    for mask in MASKS:
        table = {}
        schedules = {}
        for m in GRID:
            rules, schedules[m] = strategies(m, mask)
            for truth in GRID:
                table[m, truth] = {k: replay(truth, mask, v) for k, v in rules.items()}
        for truth in GRID:
            ref = table[truth, truth]
            optimum = ref["smart"][0]
            row = {
                "mask": mask,
                "true": truth,
                "schedule": schedules[truth],
                "oracle": {k: v[0] for k, v in ref.items()},
                "checks": ref["smart"][1],
            }
            for n in (32, 512):
                models = [samples[seed, truth][n] for seed in seeds]
                obs = [table[m, truth] for m in models]
                mean = {k: fsum(v[k][0] for v in obs) / len(obs) for k in ref}
                gap = [t["smart"][0] - t["fixed"][0] for t in obs]
                assert all(v["smart"][0] <= optimum + 1e-11 for v in obs)
                row[str(n)] = {
                    "models": models,
                    "mean": mean,
                    "regret": optimum - mean["smart"],
                    "except": (fsum(gap) - max(gap)) / (len(obs) - 1),
                }
            out.append(row)
    return {
        "fit": fits,
        "rows": out,
        "passed": all(row["512"]["except"] > 1e-11 for row in out),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
