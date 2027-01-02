"""Information left in an older context under a public return channel."""

import json
import math
from typing import NamedTuple

import numpy as np
from rtm_repair_memodaydory_mistfordfinch import a

SEEDS = range(166101001, 166101005)
PARAM = (
    (0.0, 0.5, 0.75, 0.75),
    (0.5, 0.5, 0.75, 0.75),
    (0.5, 0.9, 0.75, 0.75),
    (0.5, 0.9, 0.6, 0.9),
    (0.5, 0.9, 0.9, 0.6),
    (0.3, 0.75, 0.75, 0.75),
    (0.7, 0.75, 0.75, 0.75),
    (0.5, 0.9, 0.75, 0.75),
)


class Record(NamedTuple):
    old: np.ndarray
    recent: np.ndarray
    u: np.ndarray
    v: np.ndarray
    q: np.ndarray


class World:
    def __init__(self, rng, n, param, flip=False):
        pi, c, u, v = (np.broadcast_to(x, n) for x in param)
        self.pi = pi
        self.c = c
        old, new = rng.choice([-1.0, 1.0], (2, n))
        switch = np.where(rng.random(n) < pi, 1.0, -1.0)
        self._state = np.stack([old, new, switch])
        self._target = np.where(switch > 0, old, new)
        self.source = 1.0
        self.calls = 0

        def probe(idx, acc):
            xx = []
            for _ in range(4):
                action = rng.choice([-1.0, 1.0], n)
                try:
                    self.source = action
                    reply = (
                        self.source
                        * self._state[idx]
                        * np.where(rng.random(n) < acc, 1.0, -1.0)
                    )
                    self.calls += n
                finally:
                    self.source = 1.0
                xx.append(action * reply)
            return np.array(xx)

        x = probe(0, u)
        y = probe(1, v)
        self.cue = switch * np.where(rng.random(n) < (1 - c if flip else c), 1.0, -1.0)
        self.obs = Record(x, y, u, v, posterior(pi, c, self.cue))

    def score(self, pred, **kw):
        z = (self._target > 0).astype(int)
        return a.report(z, z, pred, **kw)


def draw(seed, k, n):
    return World(np.random.default_rng(seed), 2 * n, PARAM[k], k == 7)


def posterior(pi, c, cue):
    r = np.where(cue > 0, c, 1 - c)
    return pi * r / (pi * r + (1 - pi) * (1 - r))


def mean(evidence, u):
    return np.tanh(0.5 * np.log(u / (1 - u)) * evidence)


def values(obs):
    x, y, u, v, _q = obs
    return mean(x.sum(0), u), mean(y.sum(0), v)


def combine(o, r, q):
    return q * o + (1 - q) * r


def direct(obs):
    x, y, u, v, q = obs

    def prob(z, u):
        a = np.prod(np.where(z > 0, u, 1 - u), axis=0)
        b = np.prod(np.where(z < 0, u, 1 - u), axis=0)
        return a / (a + b)

    return 2 * (q * prob(x, u) + (1 - q) * prob(y, v)) - 1


def votes(rates):
    return {k: (v > 1e-12).astype(int) for k, v in rates.items()}


def proof(k):
    pi, c, u, v = PARAM[k]

    def mass(u):
        for i in range(5):
            l = u**i * (1 - u) ** (4 - i)
            r = u ** (4 - i) * (1 - u) ** i
            yield 0.5 * math.comb(4, i) * (l + r), (l - r) / (l + r)

    gain = closed = total = naive = 0.0
    for cue in (-1, 1):
        acc = 1 - c if k == 7 else c
        like = acc if cue > 0 else 1 - acc
        q = posterior(pi, acc, cue)
        for a1, o in mass(u):
            for a2, r in mass(v):
                w = (pi * like + (1 - pi) * (1 - like)) * a1 * a2
                true = combine(o, r, q)
                alt = combine(o, r, posterior(pi, c, cue))
                baseline = (1 if r > 1e-12 else -1) * true
                total += w
                gain += 0.5 * w * (abs(true) - baseline)
                naive += 0.5 * w * ((1 if alt > 1e-12 else -1) * true - baseline)
                closed += 0.5 * w * max(0, q * abs(o) - (1 - q) * abs(r))
    assert abs(total - 1) < 1e-12 and abs(gain - closed) < 1e-12
    return list(map(float, [gain, closed, naive]))


def trial(seed, k, n=2048):
    w = draw(seed, k, n)
    assert w.calls == 16 * n and w.source == 1
    z = w.obs
    o, r = values(z)
    m = combine(o, r, z.q)
    inv = combine(o, r, posterior(w.pi, w.c, -w.cue))
    ref = direct(z)
    err = float(abs(m - ref).max())
    pred = votes(
        {
            "memory": m,
            "direct": ref,
            "recent": r,
            "old": o,
            "prior": combine(o, r, w.pi),
            "reverse": inv,
            "known": inv if k == 7 else m,
        }
    )
    assert err < 2e-12 and np.array_equal(pred["memory"], pred["direct"])
    return w.score(
        pred,
        error=err,
        tied=int((abs(m) <= 1e-12).sum()),
        conflict=int((o * r < 0).sum()),
        changed=int((pred["memory"] != pred["recent"]).sum()),
    )


def batch(seed):
    return [[proof(k) for k in a.CASES], [trial(seed + 100 * k, k) for k in a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
