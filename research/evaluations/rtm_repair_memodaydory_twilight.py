"""TWILIGHT. Transmission errors on a single controlled verification sign."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod

import rtm_repair_memodaydory_davis as d
import rtm_repair_memodaydory_deneb as den

RATES = tuple(Q(k, 16) for k in (0, 1, 2, 4, 6, 8))
N = 8
COST = Q(1, 128)
RULE = (-1, 1)  # D=+1 flips Y, D=-1 follows Y.


def cutoff(g, reference=Q(1, 2)):
    """Unclipped crossing with the reference. Negative means never profitable."""
    return (1 - 6 * (reference - Q(1, 2) + 2 * COST) / g) / 2


def rule_net(g, r):
    return Q(1, 2) + (1 - 2 * r) * g / 6 - 2 * COST


def transmit(pair, r):
    """Mix the two observed signs only. Keep a common integer denominator."""
    a, b = r.numerator, r.denominator
    if not 0 <= 2 * a <= b:
        raise ValueError("invalid rate")
    return tuple(
        tuple((b - a) * x + a * y for x, y in zip(row, other, strict=True))
        for row, other in (pair, pair[::-1])
    )


def pool(pair):
    return tuple(map(sum, zip(*pair, strict=True)))


def action(row):
    # Unnormalized mass and E[X_target Y_probe]. Errors alone tell nothing
    # about the target F because the natural p distribution is symmetric.
    n, a = row
    if 64 * abs(a) <= n:
        return 0
    return 1 if a > 0 else -1


def score(plan, pair):
    # One action = no verification, two actions = branch on reported D.
    # H scaled by 128, counts in mass units, net scaled by 128.
    rows = (pool(pair),) if len(plan) == 1 else pair
    hit = checks = 0
    for choice, (n, a) in zip(plan, rows, strict=True):
        hit += 64 * (n + choice * a)
        if choice:
            checks += n
    verification = pool(pair)[0] if len(plan) == 2 else 0
    return hit, checks, verification, hit - checks - verification


def policy(pair):
    skip = (action(pool(pair)),)
    use = tuple(map(action, pair))
    return use if score(use, pair)[-1] > score(skip, pair)[-1] else skip


def inputs():
    grid = list(product(d.NOISE, d.EDGE, (-1, 0, 1)))
    bins = [d.histogram(d.ep.law(*args)) for args in grid]
    signs = []
    for e, _, t in grid:
        # Marginalize the unused second event on a *separate* controlled tool.
        law = den.forced(e, t, Q(1, 2))
        plus = law[0] + law[3] + (law[1] + law[4]) / 2
        if plus != (1 + t * (1 - 2 * e)) / 2:
            raise ArithmeticError("D marginal")
        signs.append(plus)
    scale = lcm(
        *(v.denominator for row in bins for v in row), *(x.denominator for x in signs)
    )
    counts = [tuple(int(x * scale) for x in row) for row in bins]
    moments = [d.mix(row, d.ROWS) for row in counts]
    g = Q(sum(m[2] for m in moments), len(grid) * scale)
    joint = []
    for plus, m in zip(signs, moments, strict=True):
        u = int(scale * plus)
        joint.append(tuple(x * y for x in (u, scale - u) for y in m[:2]))
    return counts, joint, g, scale


def data(bins, joint):
    rows = []
    for sample, _, mult in d.histories(N):
        weights = [mult * prod(row[i] for i in sample) for row in bins]
        a, b, c, e = d.mix(weights, joint)
        rows.append(((a, b), (c, e)))
    if len(rows) != comb(N + 5, 5):
        raise ArithmeticError("incomplete history")
    return rows


def evaluate(rows, g, denom, r):
    results = {k: [0] * 4 for k in ("known", "naive", "skip", "rule")}
    for pair in rows:
        noisy = transmit(pair, r)
        plans = (policy(noisy), policy(pair), (action(pool(pair)),), RULE)
        scores = [score(plan, noisy) for plan in plans]
        if scores[0][-1] != max(s[-1] for s in scores):
            raise ArithmeticError("oracle is not optimal")
        for sums, row in zip(results.values(), scores, strict=True):
            for i, v in enumerate(row):
                sums[i] += v
    mass = denom * r.denominator
    out = {"r": r}
    for name, (h, c, v, n) in results.items():
        out[name] = {
            "H": Q(h, 128 * mass),
            "J": Q(h, 128 * mass),
            "checks": Q(c, mass),
            "verification": Q(v, mass),
            "net": Q(n, 128 * mass),
        }
    if out["rule"]["net"] != rule_net(g, r):
        raise ArithmeticError("direct rule check")
    if not r and out["known"] != out["naive"]:
        raise ArithmeticError("zero-error tie")
    if r == Q(1, 2) and out["known"] != out["skip"]:
        raise ArithmeticError("uninformative check")
    for name in ("known", "naive", "rule"):
        out[name + "_minus_skip"] = out[name]["net"] - out["skip"]["net"]
    return out


def study():
    bins, joint, g, scale = inputs()
    rows = data(bins, joint)
    denom = len(bins) * scale ** (N + 2)
    if sum(pool(pair)[0] for pair in rows) != denom:
        raise ArithmeticError("posterior mass")
    values = [evaluate(rows, g, denom, r) for r in RATES]
    skip = values[0]["skip"]
    if any(v["skip"] != skip for v in values):
        raise ArithmeticError("history changed")
    clean, noisy = values[0]["naive"]["net"], values[-1]["naive"]["net"]
    return {
        "study": "TWILIGHT",
        "kind": "F",
        "n": N,
        "hypotheses": len(bins),
        "histograms": len(rows),
        "G": g,
        "cost": COST,
        "break_even": cutoff(g),
        "rule_vs_history_break_even": cutoff(g, skip["net"]),
        "naive_vs_skip_break_even": (clean - skip["net"]) / (2 * (clean - noisy))
        if clean != noisy
        else None,
        "thresholds": "Unclipped error probabilities. break_even compares the fixed no-history rule with 1/2. The other two use the optimal history-only policy as reference.",
        "methods": "known optimizes with r, naive acts as if r=0, skip refuses verification. rule always verifies and predicts -D times Y. checks counts final natural probes only.",
        "rows": values,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
