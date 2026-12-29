"""Allocate one reversible check to one of three pre-event fixtures."""

import itertools
import json

import numpy as np
import rtm_repair_memodaydory_aldercrestrail as c
from rtm_repair_memodaydory_aldercrestrail import a, b

SEEDS = range(166901001, 166901005)
G = 0.6


class Check:
    def __init__(self, w, seed):
        self._state = w._state
        self.rng = np.random.default_rng(seed + 24000)
        self.source = 1
        self.used = False

    def ask(self, action):
        assert not self.used
        self.used = True
        n = self._state.shape[1]
        assert action.shape == (n,) and np.all((action >= 0) & (action < 3))
        target = self._state[action, np.arange(n)]
        try:
            self.source = self.rng.choice([-1.0, 1.0], n)
            reply = self.source * target * np.where(self.rng.random(n) < 0.8, 1.0, -1.0)
            return reply * self.source
        finally:
            self.source = 1


def stats(z):
    o, r = a.values(z)
    q = z.q
    return (
        a.combine(o, r, q),
        np.stack([o, r, 2 * q - 1]),
        np.stack([q + (1 - q) * o * r, 1 - q + q * o * r, q * o - (1 - q) * r]),
    )


def expected(m, x, c):
    gain = np.maximum(abs(m), abs(G * c))
    variance = G**2 * (c - m * x) ** 2 / (1 - (G * x) ** 2)
    return gain, variance


def choose(g, v):
    return np.where(g >= g.max(0) - 1e-12, v, -1).round(12).argmax(0)


def take(x, k):
    return x[k, np.arange(len(k))]


def after(m, x, c, k, reply):
    y = G * reply
    return (m + y * take(c, k)) / (1 + y * take(x, k))


def exhaustive(z):
    o, r = a.values(z)
    totals = np.zeros((3, 2, 2, len(o)))
    for u, v, s in itertools.product((-1, 1), repeat=3):
        weight = (1 + o * u) * (1 + r * v) * (z.q if s > 0 else 1 - z.q) / 4
        for i, bit in enumerate((u, v, s)):
            for j, sign in enumerate((-1, 1)):
                totals[i, j, int((u if s > 0 else v) > 0)] += (
                    weight * (1 + sign * G * bit) / 2
                )
    prob = totals.sum(2)
    post = (totals[:, :, 1] - totals[:, :, 0]) / prob
    gain = 2 * totals.max(2).sum(1) - 1
    variance = (prob * post**2).sum(1) - a.direct(z) ** 2
    return gain, variance, post


def trial(seed, k, model, n=2048):
    w, job, log = c.draw(seed, k, n)
    z = w.obs
    m, x, cc = stats(z)
    g, v = expected(m, x, cc)
    h, u, post = exhaustive(z)
    action = choose(g, v)
    err = max(float(abs(g - h).max()), float(abs(u - v).max()))
    # Evaluate the exact sum on the same action, including numerical ties.
    assert np.all(take(h, action) >= h.max(0) - 2e-12)
    assert np.all(
        take(u, action) >= np.where(h >= h.max(0) - 5e-13, u, -1).max(0) - 2e-12
    )
    rates = {"dynamic": m}
    actions = {
        "memory": action,
        "square": v.round(12).argmax(0),
        "uncertain": abs(x).round(12).argmin(0),
        "old": np.zeros_like(action),
        "last": np.ones_like(action),
        "signal": np.full_like(action, 2),
    }
    for key, act in actions.items():
        check = Check(w, seed)
        reply = check.ask(act)
        assert check.source == 1 and check.used
        rates[key] = after(m, x, cc, act, reply)
        if key == "memory":
            rates["direct"] = post[act, (reply > 0).astype(int), np.arange(2 * n)]
            err = max(err, float(abs(rates[key] - rates["direct"]).max()))
        if key == "last":
            rates["recent"] = (x[1] + G * reply) / (1 + G * reply * x[1])
    return c.report(
        job.t,
        model,
        log,
        rates,
        err,
        {
            "route": np.bincount(action, minlength=3).tolist(),
            "positive": [int((g.max(0) > abs(m) + 1e-12).sum())],
        },
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
