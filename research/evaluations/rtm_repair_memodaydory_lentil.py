"""LENTIL. Optimize up to eight pairs with exact integer dynamic programming."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_maize as m

HORIZONS = (100, 1000, 10000, 100000)
BUDGET = 8


def children(w, a):
    return m.evidence(w, a, -1), m.evidence(w, a, 1)


def fee(w, k):
    return (m.SCALE // 32) * sum(w) * 16**k


def score(w, k):
    return m.terminal(w) * 16**k


def optimizer(actions, greedy=False):
    @cache
    def choose(w, k):
        # All values have denominator SCALE * 16**k, before normalizing w.
        stay = score(w, k)
        best = [n * stay for n in HORIZONS]
        picks = [None] * len(best)
        if not k:
            return best, picks
        cost = fee(w, k)
        for a in actions:
            lo, hi = children(w, a)
            if greedy:
                step = score(lo, k - 1) + score(hi, k - 1)
                options = [n * step - cost for n in HORIZONS]
            else:
                va = choose(lo, k - 1)[0]
                vb = choose(hi, k - 1)[0]
                options = [x + y - cost for x, y in zip(va, vb, strict=True)]
            for i, v in enumerate(options):
                if v > best[i]:
                    best[i], picks[i] = v, a
        return best, picks

    return choose


def materialize(choose, w, k, i):
    a = choose(w, k)[1][i]
    if a is None:
        return None, HORIZONS[i] * score(w, k)
    (l, x), (r, y) = [materialize(choose, v, k - 1, i) for v in children(w, a)]
    return [a, l, r], x + y - fee(w, k)


def fixed(w, a, n):
    if n == 0:
        return None, m.terminal(w)
    (l, x), (r, y) = [fixed(v, a, n - 1) for v in children(w, a)]
    return [a, l, r], x + y


def record(tree, value, h, k):
    return {"tree": tree, "net": str(Q(value, h * m.SCALE * sum(m.ROOT) * 16**k))}


def evaluate(k):
    if not 0 <= k <= BUDGET:
        raise ValueError("invalid budget")
    prior = m.ROOT
    plans = {h: {"none": record(None, h * score(prior, k), h, k)} for h in HORIZONS}
    states = {}
    for label, num in (("full", 6), ("fresh", 3), ("myopic", 6)):
        choose = optimizer(range(num), label == "myopic")
        for i, h in enumerate(HORIZONS):
            tree, v = materialize(choose, prior, k, i)
            if label != "myopic" and v != choose(prior, k)[0][i]:
                raise ArithmeticError("tree reconstruction error")
            plans[h][label] = record(tree, v, h, k)
        states[label] = choose.cache_info().currsize
        choose.cache_clear()
    best = {h: h * score(prior, k) for h in HORIZONS}
    for entry in plans.values():
        entry["single"] = entry["none"]
    for n in range(1, k + 1):
        for a in range(6):
            tree, v = fixed(prior, a, n)
            for h in HORIZONS:
                total = h * v * 16 ** (k - n) - n * fee(prior, k)
                if total > best[h]:
                    best[h] = total
                    plans[h]["single"] = record(tree, total, h, k)
    for row in plans.values():
        if Q(row["full"]["net"]) < max(Q(p["net"]) for p in row.values()):
            raise ArithmeticError("optimal plan lost")
    return {"budget": k, "states": states, "plans": plans}


if __name__ == "__main__":
    print(json.dumps(evaluate(BUDGET), sort_keys=True, separators=(",", ":")))
