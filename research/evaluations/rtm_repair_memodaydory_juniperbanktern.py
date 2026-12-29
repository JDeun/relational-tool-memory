"""Value an intervention before the natural report arrives."""

import itertools
import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_cedarplainmartin as e
from rtm_repair_memodaydory_cedarplainmartin import a, c

SEEDS = range(168101001, 168101005)
PARAM = (
    (0.4, 0.2, 0.03),
    (0.8, 0.2, 0.5),
    (0.8, 0.2, 0.03),
    (0.8, 0.5, 0.03),
    (0.95, 0.15, 0.01),
    (0.95, 0.55, 0.01),
    (0.7, 0.4, 0.08),
    (0.9, 0.3, 0.08),
)
SIGNS = (-1, 1)
G = 0.6
TOL = 1e-12


class View(NamedTuple):
    z: a.Record
    d: np.ndarray
    u: np.ndarray
    lam: np.ndarray


class Task:
    def __init__(self, seed, k, n, param=None, context=None, flip=False):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.n = N = 2 * n
        u, lam, h = PARAM[k] if param is None else param
        self.w = a.World(
            rng,
            N,
            (0.5, 0.5 if k % 2 == 0 else 0.78, 0.699, 0.551)
            if context is None
            else context,
            flip,
        )
        self.hist, state = c.t.history(rng, n, h, c.v.MODELS)
        self._bit = self.w._target * (2 * state.astype(float) - 1)
        self.h = h
        self.u = np.broadcast_to(u, N)
        self.lam = np.broadcast_to(lam, N)
        self.name = rng.integers(2, size=N)
        self.done = False

    def observe(self):
        log = self.hist.ask(True)
        d = 2 * c.m.filter_state(c.m.odds(log, g=0.45), self.h) - 1
        return View(self.w.obs, d, self.u, self.lam)

    def ask(self, act):
        assert (
            not self.done and act.shape == (self.n,) and np.all((act >= 0) & (act <= 3))
        )
        # Same exogenous random stream across policies. No unchosen replies.
        take = np.flatnonzero(act < 3)
        rng = np.random.default_rng(self.seed + 24000)
        noise = np.where(rng.random(self.n) < 0.8, 1.0, -1.0)[take]
        result = np.zeros(self.n)
        if len(take):
            try:
                self.w.source = rng.choice([-1.0, 1.0], len(take))
                raw = self.w.source * self.w._state[act[take], take] * noise
                result[take] = self.w.source * raw
            finally:
                self.w.source = 1.0
        return result

    def reveal(self):
        assert not self.done
        self.done = True
        rng = np.random.default_rng(self.seed + 30000)
        self._kind = (rng.random(self.n) < self.u).astype(int)
        self._answer = np.where(self._kind == 1, self._bit, 1.0)
        x = self._bit * np.where(rng.random(self.n) < 0.5 + 0.5 * self.lam, 1.0, -1.0)
        return x

    def mapped(self, y):
        return self.name ^ (y < 0).astype(int)

    def score(self, pred, err, info, **kw):
        assert self.done and err < 2e-12
        np.testing.assert_array_equal(pred["memory"], pred["direct"])
        return a.a.report(
            self.mapped(self._answer),
            self._kind,
            {k: self.mapped(y) for k, y in pred.items()},
            error=float(err),
            info=info,
            changed=int((pred["memory"] != pred["recent"]).sum()),
            conflict=int((pred["memory"] != pred["none"]).sum()),
            **kw,
        )


def view_at(w, ix):
    z, d, u, l = w
    return View(
        a.Record(z.old[:, ix], z.recent[:, ix], z.u[ix], z.v[ix], z.q[ix]),
        d[ix],
        u[ix],
        l[ix],
    )


def terms(w, x):
    return 1 - w.u + w.u * x * w.lam, w.u + (1 - w.u) * x * w.lam


def values(w):
    m, z, cc = e.stats(w.z)
    base = np.full_like(m, 0.5)
    gain = np.zeros_like(z)
    for x in SIGNS:
        t, s = terms(w, x)
        a0 = t + s * w.d * m
        b = t * z + s * w.d * cc
        base += 0.25 * abs(a0)
        gain += 0.25 * np.maximum(0, abs(G * b) - abs(a0))
    return base, gain


def choice(v):
    return np.where(v.max(0) > TOL, (v >= v.max(0) - TOL).argmax(0), 3)


def posterior(z, act, reply):
    m, x, cc = e.stats(z)
    return e.after(m, x, cc, np.minimum(act, 2), reply)


def decide(w, x, beta):
    t, s = terms(w, x)
    return np.where(t + s * w.d * beta < -TOL, -1, 1)


def counts(act):
    return np.bincount(act, minlength=4).tolist()


def enumerate_law(w):
    o, r = a.values(w.z)
    # [fixture, response, natural report, target, device]
    N = len(o)
    law = np.zeros((3, 2, 2, 2, N))
    for old, recent, sw, state in itertools.product(SIGNS, repeat=4):
        weight = (
            (1 + o * old)
            * (1 + r * recent)
            * (w.z.q if sw == 1 else 1 - w.z.q)
            * (1 + w.d * state)
            / 8
        )
        bit = state * (old if sw == 1 else recent)
        pos = 1 - w.u + w.u * (bit == 1)
        for i, value in enumerate((old, recent, sw)):
            for j, b in enumerate(SIGNS):
                p = weight * (1 + G * b * value) * 0.25
                for k, x in enumerate(SIGNS):
                    q = p * (1 + w.lam * x * bit)
                    law[i, j, k, 0] += q * (1 - pos)
                    law[i, j, k, 1] += q * pos
    v = law.max(3).sum((1, 2))
    raw = law.sum(1)
    base = raw.max(2).sum(1)
    assert np.max(abs(law.sum((1, 2, 3)) - 1)) < 2e-12
    return base[0], v - base, law


def from_law(law, act, reply, x):
    i = np.arange(len(x))
    j = (x > 0).astype(int)
    mass = law[np.minimum(act, 2), (reply > 0).astype(int), j, :, i]
    skip = act == 3
    mass[skip] = law[0].sum(0)[j[skip], :, i[skip]]
    return np.where(mass[:, 1] - mass[:, 0] < -TOL * mass.sum(1), -1, 1)


def trial(seed, k, n=2048):
    job = Task(seed, k, n)
    w = job.observe()
    base, v = values(w)
    raw, g, law = enumerate_law(w)
    err = max(float(abs(base - raw).max()), float(abs(v - g).max()))
    act = choice(v)
    ref = choice(g)
    assert np.array_equal(act, ref)
    if k < 2:
        assert (act == 3).all()
    sign, sq = e.expected(*e.stats(w.z))
    removed = w._replace(z=c.r.erase(w.z))
    actions = {
        "memory": act,
        "sign": e.choose(sign, sq),
        "square": sq.round(12).argmax(0),
        "recent": np.ones_like(act),
        "erase": choice(values(removed)[1]),
        "none": np.full_like(act, 3),
    }
    replies = {key: job.ask(i) for key, i in actions.items()}
    x = job.reveal()
    pred = {}
    for key, i in actions.items():
        z = removed.z if key == "erase" else w.z
        if key == "recent":
            r = a.values(z)[1]
            beta = (r + G * replies[key]) / (1 + G * replies[key] * r)
        else:
            beta = posterior(z, i, replies[key])
        pred[key] = decide(w, x, beta)
    pred["direct"] = from_law(law, ref, replies["memory"], x)
    info = {
        "route": counts(act),
        "differ": [
            int((actions["sign"] != actions["square"]).sum()),
            *[
                int(((act != actions[key]) & (act < 3)).sum())
                for key in ("sign", "square")
            ],
        ],
        "value": [float(base.sum()), float(v.max(0).sum())],
    }
    return job.score(pred, err, info)


def batch(seed):
    return [0, [trial(seed + 100 * k, k) for k in a.a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
