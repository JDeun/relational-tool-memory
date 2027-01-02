"""Exact marginal hit loss for uncertainty about the order of two transition laws."""

import json
from bisect import bisect_left
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_brindlelapwing as c

SEEDS = range(153201001, 153201005)


def positive_sum(scores, weights):
    # Scores are X advantages in slow,fast order. Y therefore receives fast,slow.
    ordered = sorted((F(p, q), p, q) for p, q in weights)
    ratios = []
    slow = [0]
    fast = [0]
    for ratio, p, q in ordered:
        ratios.append(ratio)
        slow.append(slow[-1] + p)
        fast.append(fast[-1] + q)
    result = 0
    for a, b in scores:
        if b == 0:
            result += max(0, a) * fast[-1]
        else:
            cut = bisect_left(ratios, F(-a, b))
            left = a * fast[cut] + b * slow[cut]
            result += left if b < 0 else a * fast[-1] + b * slow[-1] - left
    return result


def exact(turns):
    low, high = [c.laws(turns, i) for i in (1, 19)]

    def margin(x):
        l, h = x
        return 70 * (l + h) - 15 * (l + 9 * h)

    scores = [(margin(x), margin(y)) for x, y in zip(low, high)]
    weights = list(zip(c.likelihood(low, True), c.likelihood(high, True)))
    den = 2 * (192 * 10 * 8 * 20) ** turns * 1920
    assert sum(p for p, q in weights) == sum(q for p, q in weights) == den
    solo = sum(max(0, a + b) for a, b in scores)
    clair = sum(max(0, a) + max(0, b) for a, b in scores)
    both = positive_sum(scores, weights)
    if turns <= 2:
        assert both == sum(max(0, a * q + b * p) for a, b in scores for p, q in weights)
    values = [
        F(2, 3) + z for z in [F(solo, 2 * den), F(both, 2 * den**2), F(clair, 2 * den)]
    ]
    if turns == 6:
        assert values[0] < values[1] < values[2]
    return values, np.array(scores, dtype=object), np.array(weights, dtype=object)


def sample(seed, scores, weights):
    rng = np.random.default_rng(seed)
    order = rng.random(c.N) < 0.5
    t = c.Tool(
        rng,
        (c.N, 2),
        c.Params(delta=np.where(order[:, None], [0.05, 0.95], [0.95, 0.05])),
        6,
    )
    key = np.zeros((c.N, 2), np.int32)
    for j in range(6):
        a, b = t.read(j)
        v = t.do(j, ~b)
        key = key * 5 + np.where(a == b, a + 2 * (v != b), 4)
    assert t.calls == 12 * c.N
    a, b = t.read(6)
    ok = a[:, 0] & b[:, 0]
    i, j = scores[key[:, 0]].T
    p, q = weights[3 * key[:, 1] + np.where(a[:, 1] == b[:, 1], a[:, 1], 2)].T
    one = ok & (i + j > 0)
    two = ok & (i * q + j * p > 0)
    # Only the evaluation ceiling receives the true order.
    ideal = ok & (np.where(order, i, j) > 0)
    gold = t.truth[-1][:, 0]
    good = [vote == gold for vote in (one, two, ideal)]
    return [
        [int(v.sum()) for v in good],
        [
            [int((v & ~w).sum()), int((~v & w).sum())]
            for v, w in [(good[1], good[0]), (good[2], good[1])]
        ],
    ]


def study(seeds):
    checks = [[str(v) for v in exact(n)[0]] for n in (1, 2)]
    values, scores, weights = exact(6)
    rows = [sample(s, scores, weights) for s in seeds]
    n = len(rows) * c.N
    for p, hits in zip(map(float, values), zip(*(y[0] for y in rows))):
        assert abs(sum(hits) - n * p) < 5 * (n * p * (1 - p)) ** 0.5
    return {"exact": list(map(str, values)), "short": checks, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
