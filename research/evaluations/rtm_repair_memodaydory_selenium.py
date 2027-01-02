"""SELENIUM. Adaptive calibration of the population and its shared sensor."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import comb

import rtm_repair_memodaydory_gallium as g

LIMIT = 15
PRICES = (1, 2)
FEE = 512
SCALE = 256
ROWS = tuple(tuple(int(g.agree(s, w, k) * SCALE) for s, w in g.WORLDS) for k in "TJ")
P = (Q(1, 2), Q(15, 16))
V = (Q(1, 2), Q(7, 8), Q(1))


def children(state, action):
    nt, t, nj, j = state
    for bit in (0, 1):
        yield (nt, t, nj + 1, j + bit) if action else (nt + 1, t + bit, nj, j)


@cache
def likelihood(state):
    nt, t, nj, j = state
    return tuple(
        a**t
        * (SCALE - a) ** (nt - t)
        * b**j
        * (SCALE - b) ** (nj - j)
        * SCALE ** (LIMIT - nt - nj)
        for a, b in zip(*ROWS, strict=True)
    )


def prior(p, v):
    return tuple(
        int(128 * (p if s == 1 else 1 - p) * (v if w == 1 else 1 - v))
        for s, w in g.WORLDS
    )


def trial(p, v, m):
    root = (0, 0, 0, 0)
    weights = prior(p, v)
    den = sum(weights) * SCALE**LIMIT
    loss = m * FEE // 16

    @cache
    def node(state):
        a, b, c, d = [u * x for u, x in zip(weights, likelihood(state), strict=True)]
        return a + b + c + d, loss * min(a + b, c + d), 1 if a + b <= c + d else -1

    @cache
    def plan(state, allowed):
        mass, stop, _ = node(state)
        best = stop, -1
        if state[0] + state[2] < LIMIT:
            for action in range(allowed):
                cost = mass * PRICES[action] + sum(
                    plan(z, allowed)[0] for z in children(state, action)
                )
                if cost < best[0]:
                    best = cost, action
        return best

    def fixed(nt, nj):
        return den * (nt + 2 * nj) + sum(
            comb(nt, t) * comb(nj, j) * node((nt, t, nj, j))[1]
            for t in range(nt + 1)
            for j in range(nj + 1)
        )

    val, _, nt, nj = min(
        (fixed(x, y), x + 2 * y, x, y)
        for x in range(LIMIT + 1)
        for y in range(LIMIT - x + 1)
    )

    def score(k, target, allowed):
        counts = [[0] * 4 for _ in g.WORLDS]
        frontier = {root: 1}
        while frontier:
            after = {}
            for state, num in frontier.items():
                x, _, y, _ = state
                if k == "fixed":
                    action = 0 if x < nt else 1 if y < nj else -1
                else:
                    action = plan(state, allowed)[1]
                if action < 0:
                    sign = node(state)[2]
                    for i, (s, _) in enumerate(g.WORLDS):
                        prob = num * weights[i] * likelihood(state)[i]
                        for col, z in enumerate((1, s != sign, x, y)):
                            counts[i][col] += prob * z
                else:
                    for nxt in children(state, action):
                        after[nxt] = after.get(nxt, 0) + num
            frontier = after

        def report(c):
            total, wrong, t, j = map(sum, zip(*c, strict=True))
            if not total:
                return None
            return {
                "wrong": Q(wrong, total),
                "T": Q(t, total),
                "J": Q(j, total),
                "loss": Q(loss * wrong + t + 2 * j, total * FEE),
            }

        result = report(counts)
        if sum(x[0] for x in counts) != den or result["loss"] != Q(target, den * FEE):
            raise ArithmeticError("replay")
        return {"mix": result, "W-": report(counts[0::2]), "W+": report(counts[1::2])}

    paths = {
        k: score(k, plan(root, i)[0], i) for i, k in enumerate(("skip", "T", "both"))
    }
    paths["fixed"] = score("fixed", val, 0)
    if any(v["mix"]["loss"] < paths["both"]["mix"]["loss"] for v in paths.values()):
        raise ArithmeticError("adaptive optimum")
    plan.cache_clear()
    node.cache_clear()
    return {"p": p, "v": v, "m": m, "paths": paths}


if __name__ == "__main__":
    print(
        json.dumps(
            [trial(p, v, m) for p, v, m in product(P, V, (1, 16))],
            sort_keys=True,
            allow_nan=False,
            default=str,
        )
    )
