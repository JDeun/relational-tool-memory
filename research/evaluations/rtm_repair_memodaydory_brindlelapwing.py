"""A two-probe information bound, with integer probabilities and a reachable regret witness."""

import json
from fractions import Fraction as F

import numpy as np
from rtm_repair_memodaydory_rimeheron import Params, Tool

SEEDS = range(152501001, 152501005)
N = 65536


def laws(turns, step):
    v = [(1, 1)]
    for _ in range(turns):
        out = []
        for lo, hi in v:
            for a, b in [(104, 59), (88, 43), (104, 59), (88, 43), (0, 90)]:
                k = len(out) % 5
                u, w = (1, 7) if k < 2 else (7, 1) if k < 4 else (0, 8)
                l = lo * (a * u + 9 * b * w)
                h = hi * (9 * a * u + b * w)
                out.append(((20 - step) * l + step * h, step * l + (20 - step) * h))
        v = out
    assert sum(l + h for l, h in v) == 2 * (192 * 10 * 8 * 20) ** turns
    return v


def likelihood(v, latest):
    if not latest:
        return [l + h for l, h in v]
    prob = [
        l * (a + 9 * b) + h * (9 * a + b)
        for l, h in v
        for a, b in [(104, 59), (88, 43), (0, 90)]
    ]
    assert sum(prob) == 1920 * sum(l + h for l, h in v)
    return prob


def success(p, q, brute=False):
    assert sum(p) == sum(q) > 0
    den = 2 * sum(p) ** 2
    if brute:
        return F(
            sum(max(a * d, b * c) for a, b in zip(p, q) for c, d in zip(p, q)), den
        )
    total = acc = 0
    for x, y in sorted(zip(p, q), key=lambda z: F(*z)):
        total += x * (y + 2 * acc)
        acc += y
    return F(total, den)


def example(left, right):
    # At identical histories and final 11 on each axis, either order has equal evidence.
    def joint(v):
        l, h = v
        r = l + 9 * h
        w = 10 * (l + h)
        return (18 * w + 30 * r, 25 * w + 15 * r)

    den = 2 * (192 * 10 * 8 * 20) ** 6
    for j, (x, y) in enumerate(zip(left, right)):
        a, b = joint(x), joint(y)
        if (a[0] - a[1]) * (b[0] - b[1]) >= 0:
            continue
        oracle = max(a) * max(b)
        opt = max(F(a[i] * b[k] + a[k] * b[i], 2) for i in range(2) for k in range(2))
        prob = F(sum(a) * sum(b), (1920 * den) ** 2)
        gain = F(oracle - opt, sum(a) * sum(b))
        assert min(prob, gain) > 0
        return [j, str(prob), str(gain)]
    raise AssertionError("no opposed decisions")


def exact(turns):
    a, b = laws(turns, 1), laws(turns, 19)
    values = []
    tables = []
    for latest in (False, True):
        p, q = likelihood(a, latest), likelihood(b, latest)
        score = success(p, q)
        if turns <= 2:
            assert score == success(p, q, True)
        values.append(str(score))
        keys = [F(x, y) for x, y in zip(p, q)]
        ranks = {k: i for i, k in enumerate(sorted(set(keys)))}
        tables.append(np.array([ranks[k] for k in keys]))
    assert F(values[0]) <= F(values[1]) < 1
    return values, tables, (example(a, b) if turns == 6 else None)


def sample(seed, tables):
    rng = np.random.default_rng(seed)
    orientation = rng.random(N) < 0.5
    delta = np.where(orientation[:, None], [0.05, 0.95], [0.95, 0.05])
    t = Tool(rng, (N, 2), Params(delta=delta), 6)
    idx = np.zeros((N, 2), np.int32)
    for j in range(6):
        a, b = t.read(j)
        reply = t.do(j, ~b)
        idx = 5 * idx + np.where(a == b, a + 2 * (reply != b), 4)
    assert t.calls == 12 * N
    a, b = t.read(6)
    curr = idx * 3 + np.where(a == b, a, 2)
    decisions = []
    for values, key in zip(tables, [idx, curr]):
        x, y = values[key].T
        decisions.append(np.where(x == y, t.coins[-1][:, 0], x > y))
    return [int((s == orientation).sum()) for s in decisions]


def study(seeds):
    small = exact(2)[0]
    values, tables, witness = exact(6)
    rows = [sample(s, tables) for s in seeds]
    n = N * len(rows)
    for k, counts in zip(values, zip(*rows)):
        p = float(F(k))
        assert abs(sum(counts) - n * p) < 5 * (n * p * (1 - p)) ** 0.5
    return {"short": small, "exact": values, "witness": witness, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
