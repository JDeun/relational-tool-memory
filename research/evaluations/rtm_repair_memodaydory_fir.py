"""FIR. Learn a conditional event law from anonymous port reads in controlled runs."""

import json
import sys
from fractions import Fraction as F
from itertools import combinations, product
from math import lcm, prod
from pathlib import Path
from typing import NamedTuple

SIGNS = (-1, 1)
KEYS = tuple(product(SIGNS, repeat=7))
PLANS = tuple(sorted(steps for n in range(3) for steps in combinations(range(4), n)))
ROOTS = tuple(abc + (0,) * 4 for abc in product(SIGNS, repeat=3))


def count(rows):
    out = [[0] * 128 for _ in range(8)]
    for row in rows:
        if len(row) != 10 or not set(row) <= set(SIGNS):
            raise ValueError("invalid signed event")
        k = sum((v > 0) << i for i, v in enumerate(reversed(row)))
        out[k >> 7][k & 127] += 1
    return out


def positive(freq, j):
    return sum(v for z, v in zip(KEYS, freq, strict=True) if z[j] > 0)


def instrument(freq):
    groups = [freq[:4], freq[4:]]
    totals = [sum(map(sum, g)) for g in groups]
    if min(totals) <= 0:
        raise ValueError("both source conditions needed")
    rates = [
        tuple(
            F(sum(positive(r, j) for r in group), t)
            for group, t in zip(groups, totals, strict=True)
        )
        for j in range(3, 7)
    ]
    best = max(range(4), key=lambda i: abs(rates[i][1] - rates[i][0]))
    return best, rates


def fraction(rates, k, n):
    lo, hi = rates
    if not 0 <= k <= n or n < 1:
        raise ValueError("invalid calibration")
    if hi == lo:
        return F(1, 2)
    return min(F(1), max(F(0), (F(k, n) - lo) / (hi - lo)))


def smooth(freq, independent):
    if len(freq) != 8 or any(len(r) != 128 or min(r) < 0 for r in freq):
        raise ValueError("signed rows of seven ports")
    weights = []
    for row in freq:
        if independent:
            marg = [
                (1 + 2 * (sum(row) - positive(row, j)), 1 + 2 * positive(row, j))
                for j in range(7)
            ]
            cells = [
                prod(m[s > 0] for m, s in zip(marg, key, strict=True)) for key in KEYS
            ]
        else:
            cells = [2 * n + 1 for n in row]
        weights.append(cells)
    den = lcm(*map(sum, weights))
    return [[v * (den // sum(row)) for v in row] for row in weights]


def observe(z, port, sign):
    if not 0 <= port <= 3 or z[3 + port] or sign not in SIGNS:
        raise ValueError("invalid intervention")
    return (*z[: 3 + port], sign, *z[4 + port :])


def marginalize(weights):
    states = {}
    for j, word in enumerate(KEYS):
        col = tuple(row[j] for row in weights)
        for plan in PLANS:
            z = word[:3] + tuple(word[3 + i] if i in plan else 0 for i in range(4))
            v = states.setdefault(z, [0] * 8)
            for i, a in enumerate(col):
                v[i] += a
    return states


class Value(NamedTuple):
    mass: int
    correct: int
    calls: int

    @property
    def net(self):
        return 64 * self.correct - self.calls

    def metrics(self):
        return {
            "joint": str(F(self.correct, self.mass)),
            "hit": str(F(self.mass + 2 * self.correct, 3 * self.mass)),
            "calls": str(F(self.calls, self.mass)),
            "net": str(F(self.net, 64 * self.mass)),
        }


def combine(rows, charge=False):
    n, c, k = map(sum, zip(*rows, strict=True))
    return Value(n, c, k + n if charge else k)


def plan(states, q):
    if not 0 <= q <= 1:
        raise ValueError("mixing weight")
    lo, hi = q.denominator - q.numerator, q.numerator
    opt, stop, decisions, posterior, options = {}, {}, {}, {}, {}
    for z in sorted(states, key=lambda z: z.count(0)):
        w = states[z]
        row = tuple(w[i] * lo + w[i + 4] * hi for i in range(4))
        answer = max(range(4), key=lambda i: (row[i], i))
        posterior[z] = row
        best = stop[z] = Value(sum(row), row[answer], 0)
        choices = {0: best}
        action = 0
        if z.count(0) > 2:
            for i in range(4):
                if z[3 + i]:
                    continue
                nxt = combine((opt[observe(z, i, s)] for s in SIGNS), True)
                if nxt.mass != best.mass:
                    raise ArithmeticError("mass")
                choices[i + 1] = nxt
                if nxt.net > best.net:
                    best, action = nxt, i + 1
        decisions[z] = (action, answer)
        opt[z] = best
        options[z] = choices

    def predetermined(z, steps):
        if not steps:
            return stop[z]
        return combine(
            (predetermined(observe(z, steps[0], s), steps[1:]) for s in SIGNS), True
        )

    menu = {p: {z: predetermined(z, p) for z in ROOTS} for p in PLANS}
    fixed = max(PLANS, key=lambda p: combine(menu[p].values()).net)
    context = {z: max(PLANS, key=lambda p: menu[p][z].net) for z in ROOTS}
    scores = {
        "none": combine(menu[()].values()),
        "fixed": combine(menu[fixed].values()),
        "context": combine(menu[context[z]][z] for z in ROOTS),
        "adaptive": combine(opt[z] for z in ROOTS),
    }
    if not all(v.mass == scores["none"].mass for v in scores.values()):
        raise ArithmeticError("root normalization")
    return decisions, posterior, options, fixed, context, scores


def fit(device):
    freq = count(device["rows"])
    port, rates = instrument(freq)
    diagnostics = {}
    for dep in (False, True):
        states = marginalize(smooth(freq, dep))
        records = {}
        for q in (F(1, 8), F(1, 2), F(7, 8)):
            dec, _, _, fixed, _, scores = plan(states, q)
            records[str(q)] = {
                "fixed": fixed,
                "first": [dec[k][0] for k in ROOTS],
                "scores": {k: v.metrics() for k, v in scores.items()},
            }
        diagnostics["product" if dep else "joint"] = records
    return {
        "seed": device["seed"],
        "freq": freq,
        "port": port,
        "rates": rates,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    devices = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps([fit(d) for d in devices], default=str, sort_keys=True))
