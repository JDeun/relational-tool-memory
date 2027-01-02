"""Paired next-event copy experiment. No generator state enters a policy."""

import json
from fractions import Fraction as F
from itertools import product
from typing import NamedTuple

import numpy as np

SEEDS = range(149901001, 149901005)
DELTAS = (F(0), F(1, 20), F(1, 4), F(1, 2))
LEVELS = (F(1, 10), F(9, 10))
ACTIONS = ("passive", "active", "random")


class Params(NamedTuple):
    low: float = 0.1
    high: float = 0.9
    delta: float = 0.05
    error: float = 0.125


def joint(r, h, a, b):
    like = lambda t: F(5 if h == t else 3, 8)
    return F(1 if h else 2, 3) * like(a) * (r * (a == b) + (1 - r) * like(b))


def history(r, a, b, s, v):
    # Sum the hypothesis AFTER combining observation and response on each branch.
    return sum(
        joint(t, h, a, b) * (r if t else 1 - r) * F(7 if v == (s if t else b) else 1, 8)
        for h, t in product(range(2), repeat=2)
    )


def exact(delta):
    if not isinstance(delta, F):
        raise TypeError("rational transition required")
    raw = {k: [F() for _ in range(4)] for k in ACTIONS}
    fix = loss = F()
    for a, b, x, y in product(range(2), repeat=4):
        prob = {}
        for active, v in product(range(2), repeat=2):
            s = b ^ active
            p = [
                sum(
                    history(r, a, b, s, v)
                    * ((1 - delta) * joint(r, h, x, y) + delta * joint(1 - r, h, x, y))
                    / 2
                    for r in LEVELS
                )
                for h in range(2)
            ]
            prob[active, v] = p
            # A second derivation through Bayes updating, without reading the target twice.
            lh = [history(r, a, b, s, v) for r in LEVELS]
            w = delta + (1 - 2 * delta) * lh[1] / sum(lh)
            pi = LEVELS[0] + (LEVELS[1] - LEVELS[0]) * w
            assert p[1] / sum(p) == joint(pi, 1, x, y) / sum(
                joint(pi, h, x, y) for h in range(2)
            )
            assert (p[1] > p[0]) == (x == y == 1 and w < F(11, 24))
            for k, z in [(ACTIONS[active], 1), ("random", F(1, 2))]:
                row = raw[k]
                row[0] += z * sum(p)
                row[1] += z * max(p)
                row[2] += z * p[0] * p[1] / sum(p)
                row[3] += z * min(p)
        vote = lambda p: int(p[1] > p[0])
        old = vote(prob[0, 0])
        assert old == vote(prob[0, 1])
        for v in range(2):
            p = prob[1, v]
            if vote(p) != old:
                fix += max(p)
                loss += min(p)
    assert all(z[0] == z[1] + z[3] == 1 for z in raw.values())
    gain = raw["active"][1] - raw["passive"][1]
    assert gain == fix - loss == 2 * (raw["random"][1] - raw["passive"][1])
    if 0 <= delta <= F(1, 2):
        assert raw["passive"][1] == F(2, 3) + max(F(), 43 - 96 * delta) / 8192
        assert (
            gain
            == (max(F(), 16558 - 40896 * delta) + max(F(), 24494 - 59328 * delta))
            / 11796480
        )
    return {k: [str(v[1]), str(v[2]), str(v[1] ** 2)] for k, v in raw.items()} | {
        "repair": [str(fix), str(loss)]
    }


class Tool:
    """The simulator owns the causal branch. The caller sees two ports and one reply."""

    def __init__(self, rng, shape, spec, length):
        self.swap = bool(rng.integers(2))
        self.flip = rng.integers(2, size=2, dtype=np.int8)
        high = rng.random(shape) < 0.5
        self.observed = []
        self._c = []
        self._noise = []
        self.truth = []
        self.groups = []
        self.coins = []
        self.calls = 0
        for _ in range(length + 1):
            h = rng.random(shape) < 1 / 3
            c = rng.random(shape) < np.where(high, spec.high, spec.low)
            a = h ^ (rng.random(shape) < 3 / 8)
            b = np.where(c, a, h ^ (rng.random(shape) < 3 / 8))
            self._c.append(c)
            self._noise.append(rng.random(shape) < spec.error)
            self.truth.append(h)
            self.groups.append(high)
            self.coins.append(rng.random(shape) < 0.5)
            wire = (b, a) if self.swap else (a, b)
            self.observed.append(tuple(t ^ bool(f) for t, f in zip(wire, self.flip)))
            high = high ^ (rng.random(shape) < spec.delta)

    def read(self, i):
        a, b = (t ^ bool(f) for t, f in zip(self.observed[i], self.flip))
        return (b, a) if self.swap else (a, b)

    def do(self, i, s, which=None):
        # An intervention preserves that incident's independent background and error.
        b = self.read(i)[1]
        if which is None:
            c, e = self._c[i], self._noise[i]
        else:
            idx = (np.arange(len(b)), which)
            c, b, e = self._c[i][idx], b[idx], self._noise[i][idx]
        assert s.shape == b.shape
        self.calls += s.size
        return np.where(c, s, b) ^ e


def answer(pi, a, b):
    # Integer-scaled joint likelihoods after mixing the two causal hypotheses.
    L1 = (3 + 2 * a) * np.where(
        a == b, 8 * pi + (1 - pi) * (3 + 2 * b), (1 - pi) * (3 + 2 * b)
    )
    L0 = (
        2
        * (5 - 2 * a)
        * np.where(a == b, 8 * pi + (1 - pi) * (5 - 2 * b), (1 - pi) * (5 - 2 * b))
    )
    return L1 / (L1 + L0)


def likelihood(a, b, s, v, e):
    same = a == b
    return (
        (88 + 16 * (~a)) * same * np.where(v == s, 1 - e, e),
        np.where(same, 59 - 16 * a, 45) * np.where(v == b, 1 - e, e),
    )


def update(w, L, T, p):
    high = p.high * L + (1 - p.high) * T
    low = p.low * L + (1 - p.low) * T
    return p.delta + (1 - 2 * p.delta) * w * high / (w * high + (1 - w) * low)


def bits(q):
    return q > 0.5


def hits(right):
    return [*map(int, right.sum(0)), int(right.all(1).sum())]


def run_pair(seed, spec, n=32768):
    t = Tool(np.random.default_rng(seed), (n, 2), spec, 1)
    a, b = t.read(0)
    x, y = t.read(1)
    out = {}
    votes = {}
    for k, s in zip(ACTIONS, (b, ~b, t.coins[0])):
        v = t.do(0, s)
        w = update(0.5, *likelihood(a, b, s, v, spec.error), spec)
        q = answer(spec.low + (spec.high - spec.low) * w, x, y)
        good = bits(q) == t.truth[1]
        votes[k] = good
        out[k] = [
            hits(good),
            float(np.square(q - t.truth[1]).mean()),
            float((2 * good.astype(int) - 1).mean()),
        ]
    f, g = [votes[k] for k in ACTIONS[:2]]
    out["change"] = [
        [int(np.sum(~u & v)), int(np.sum(u & ~v))]
        for u, v in zip([*f.T, f.all(1)], [*g.T, g.all(1)])
    ]
    out["calls"] = t.calls
    out["ports"] = [int(t.swap), *map(int, t.flip)]
    assert t.calls == 6 * n
    return out


def study(seeds):
    result = {}
    for j, d in enumerate(DELTAS):
        ref = exact(d)
        records = [run_pair(s + 100 * j, Params(delta=float(d))) for s in seeds]
        n = len(seeds) * 32768
        for name in ACTIONS:
            m = float(F(ref[name][0]))
            for h, p in zip(
                np.sum([r[name][0] for r in records], axis=0), (m, m, m * m)
            ):
                assert abs(h - n * p) <= 6 * (n * p * (1 - p)) ** 0.5
        result[str(d)] = {"exact": ref, "runs": records}
    return result


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
