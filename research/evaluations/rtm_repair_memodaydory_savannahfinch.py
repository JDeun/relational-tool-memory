"""Exact finite-horizon diagnosis and transferred policies for correlated instruments."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_snowgrebe as t

COST = tuple(Q(k, 100) for k in (1, 4, 6))
ROOT = (-1, -1, -1)
BITS = tuple(product((0, 1), repeat=3))


@cache
def likelihood(h, shared):
    out = []
    for k in t.C:
        delta = [a ^ t.bit(k, i) for i, a in enumerate(h) if a >= 0]
        if shared:
            prob = (
                Q(not delta)
                if not delta
                else Q(0)
                if len(set(delta)) > 1
                else Q(3 - 2 * delta[0], 4)
            )
        else:
            prob = Q(3 ** delta.count(0), 4 ** len(delta))
        out.append(prob / 3)
    return tuple(out)


def replace(h, i, a):
    return h[:i] + (a,) + h[i + 1 :]


def stop(p):
    mass = sum(p)
    if not mass:
        return Q(0), "hold"
    best = max(p)
    if 4 * best <= 3 * mass:
        return mass / 4, "hold"
    return mass - best, str(p.index(best))


@cache
def optimal(h, shared):
    p = likelihood(h, shared)
    best = stop(p)
    for i, x in enumerate(h):
        if x >= 0:
            continue
        risk = sum(p) * COST[i] + sum(
            optimal(replace(h, i, a), shared)[0] for a in (0, 1)
        )
        if risk < best[0]:
            best = risk, "QIR"[i]
    return best


def evaluate(truth, assumed):
    held = err = paid = reads = Q(0)
    for h in BITS:
        for k, weight in enumerate(likelihood(h, truth)):
            if not weight:
                continue
            state = ROOT
            while True:
                a = optimal(state, assumed)[1]
                if a == "hold":
                    held += weight
                    break
                if a.isdigit():
                    err += weight * (int(a) != k)
                    break
                i = "QIR".index(a)
                paid += weight * COST[i]
                reads += weight
                state = replace(state, i, h[i])
    loss = held / 4 + err + paid
    if truth == assumed:
        assert loss == optimal(ROOT, truth)[0]
    assert loss >= optimal(ROOT, truth)[0]
    return {
        "truth": truth,
        "assumed": assumed,
        "first": optimal(ROOT, assumed)[1],
        "hold": str(held),
        "error": str(err),
        "cost": str(paid),
        "reads": str(reads),
        "total": str(loss),
    }


def study():
    classes = {}
    for n in (1, 2, 3):
        classes[n] = [
            sum(a > 0 for a in likelihood(h + (-1,) * (3 - n), True))
            for h in product((0, 1), repeat=n)
        ]
    for h in BITS:
        if not sum(likelihood(h, True)):
            continue
        sign = h[0] ^ h[1] ^ h[2]
        k = next(i for i, v in enumerate(likelihood(h, True)) if v)
        assert all((h[i] ^ sign) == t.bit(k, i) for i in t.C)
    return {
        "support": classes,
        "rows": [evaluate(a, b) for a, b in product((False, True), repeat=2)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
