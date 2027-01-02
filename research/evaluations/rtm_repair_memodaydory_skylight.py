"""SKYLIGHT. Value of uncertainty when every current estimate is neutral."""

import json
from fractions import Fraction as Q

import rtm_repair_memodaydory_spray as s

HALF = Q(1, 2)
LEAVES = {
    "none": ("",),
    "once": ("0", "1"),
    "after0": ("00", "01", "1"),
    "after1": ("0", "10", "11"),
    "twice": ("00", "01", "10", "11"),
}


def normalize(weights):
    return tuple(x / sum(weights) for x in weights)


def variance(weights):
    if s.mean(weights) != HALF or weights[0] != weights[2]:
        raise ValueError("Expected a symmetric distribution")
    return sum(
        w * (p - HALF) ** 2 for w, p in zip(normalize(weights), s.PRIOR, strict=True)
    )


def restore(v):
    if not 0 <= v <= Q(1, 16):
        raise ValueError("Impossible variance")
    return 8 * v, 1 - 16 * v, 8 * v


def lines(weights, curve):
    tree = s.tree(normalize(weights))
    out = {}
    for key, leaves in LEAVES.items():
        if sum(sum(tree[l]) for l in leaves) != 1:
            raise ArithmeticError("Missing mass")
        slope = cost = Q(0)
        for leaf in leaves:
            w = tree[leaf]
            pred = s.mean(w)
            net, _ = s.k.score(curve, pred, pred)
            slope += sum(w) * net
            cost += sum(w) * len(leaf) * s.COST
        out[key] = (slope, cost)
    return out


def optimum(pay, horizon):
    values = {key: slope * horizon - cost for key, (slope, cost) in pay.items()}
    winner = max(values, key=values.get)
    return winner, values[winner]


def first(pay):
    baseline = pay["none"][0]
    steps = [
        cost // (slope - baseline) + 1
        for slope, cost in pay.values()
        if slope > baseline
    ]
    if not steps:
        return None
    n = min(steps)
    if optimum(pay, n - 1)[0] != "none" or optimum(pay, n)[1] <= baseline * n:
        raise ArithmeticError("Threshold")
    return n


def evaluate():
    states = [s.deploy(row, HALF) for row, _, _ in s.k.update(12)]
    pooled = tuple(map(sum, zip(*states, strict=True)))
    if pooled != (Q(1, 3),) * 3:
        raise ArithmeticError("Prior")
    points = sorted(
        {s.mean(x) for state in [*states, pooled] for x in s.tree(state).values()}
    )
    curve = s.k.values(points)
    blind = lines(pooled, curve)
    rows = []
    for j, state in enumerate(states):
        v = variance(state)
        if restore(v) != normalize(state):
            raise ArithmeticError("Moment restoration")
        pay = lines(state, curve)
        k = first(pay)
        winner, value = optimum(pay, 1024)
        other, _ = s.decide(
            {
                key: s.stop(x, len(key), 1024, curve)
                for key, x in s.tree(normalize(state)).items()
            }
        )
        if value != other["adaptive"].net:
            raise ArithmeticError("Bellman cross-check")
        rows.append(
            {
                "j": j,
                "weight": sum(state),
                "variance": v,
                "first": k,
                "plan": winner,
                "net": value,
                "auditGain": value - 1024 * pay["none"][0],
                "pay": pay,
            }
        )
    gains = []
    for h in (1, 32, 256, 1024, 4096):
        blind_action, base = optimum(blind, h)
        full = sum(r["weight"] * optimum(r["pay"], h)[1] for r in rows)
        if full < base:
            raise ArithmeticError("Value of information")
        gains.append(
            {
                "horizon": h,
                "pooledPlan": blind_action,
                "pooled": base,
                "full": full,
                "gain": full - base,
            }
        )
    return {"firstPooled": first(blind), "rows": rows, "gains": gains}


if __name__ == "__main__":
    print(json.dumps(evaluate(), sort_keys=True, default=str, separators=(",", ":")))
