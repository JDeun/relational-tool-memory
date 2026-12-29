"""Condition both checking and prediction on one uncertain cause."""

import itertools
import json

import numpy as np
import rtm_repair_memodaydory_juniperbanktern as a

SEEDS = range(168701001, 168701005)
COEF = np.array([[0.45, 0.45, 0.35], [0.45, -0.45, 0.55]])


def config(k):
    u, l, _ = a.PARAM[k - k % 2]
    return (u, l, 0.5 if k % 2 == 0 else 0.02), (
        0.5,
        0.5 if k // 2 % 2 == 0 else 0.78,
        0.699,
        0.551,
    )


class Joint(a.Task):
    def __init__(self, seed, k, n, coef=COEF):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.n = N = 2 * n
        (u, l, self.h), context = config(k)
        self.w = a.a.World(rng, N, context)
        self.hist, state = a.c.t.history(rng, n, self.h, a.c.v.MODELS)
        self._cause = 2 * state.astype(float) - 1
        self._bit = self.w._target * self._cause
        self._coef = coef
        self.u = np.broadcast_to(u, N)
        self.lam = np.broadcast_to(l, N)
        self.name = rng.integers(2, size=N)
        self.done = False

    def ask(self, act):
        assert not self.done and np.all((0 <= act) & (act <= 3))
        ix = np.flatnonzero(act < 3)
        rng = np.random.default_rng(self.seed + 24000)
        draws = rng.random(self.n)[ix]
        out = np.zeros(self.n)
        if len(ix):
            par = (
                self._coef[:, act[ix]]
                if self._coef.ndim == 2
                else self._coef[:, act[ix], ix]
            )
            rho = par[0] + par[1] * self._cause[ix]
            try:
                self.w.source = rng.choice([-1.0, 1.0], len(ix))
                signal = self.w.source * self.w._state[act[ix], ix]
                out[ix] = (
                    self.w.source * signal * np.where(draws < (1 + rho) / 2, 1.0, -1.0)
                )
            finally:
                self.w.source = 1.0
        return out


def channels(w, coef=COEF, independent=False, recent=False):
    m, z, cc = a.e.stats(w.z)
    if recent:
        m = z[1]
        cc[1] = 1
    aa, dd = coef[:, :, None] if coef.ndim == 2 else coef
    prob = aa + dd * w.d
    return w.d * m, prob * z, (prob * w.d if independent else aa * w.d + dd) * cc


def gains(w, rows, guard=False):
    m, p, q = rows
    out = np.zeros_like(p)
    for x in a.SIGNS:
        t, s = a.terms(w, x)
        raw = t + s * m
        part = np.maximum(0.0, abs(t * p + s * q) - abs(raw)) * 0.25
        if guard:
            part[:, raw >= -a.TOL] = 0.0
        out += part
    return out


def predict(w, rows, act, reply, x):
    m, p, q = rows
    t, s = a.terms(w, x)
    j = np.minimum(2, act)
    margin = t + s * m + reply * (t * a.e.take(p, j) + s * a.e.take(q, j))
    return np.where(margin < -a.TOL, -1, 1)


def enumerate_law(w):
    o, r = a.a.values(w.z)
    law = np.zeros((3, 2, 2, 2, len(o)))
    for old, new, sw, cause in itertools.product(a.SIGNS, repeat=4):
        rule = old if sw == 1 else new
        bit = rule * cause
        w0 = (
            (1 + o * old)
            * (1 + r * new)
            * (w.z.q if sw == 1 else 1 - w.z.q)
            * (1 + w.d * cause)
            / 8
        )
        pos = 1 - w.u + w.u * (bit == 1)
        for i, latent in enumerate((old, new, sw)):
            corr = COEF[0, i] + COEF[1, i] * cause
            for j, reply in enumerate(a.SIGNS):
                p = w0 * (1 + corr * latent * reply) / 4
                for k, x in enumerate(a.SIGNS):
                    val = p * (1 + x * w.lam * bit)
                    law[i, j, k, 0] += val * (1 - pos)
                    law[i, j, k, 1] += val * pos
    assert np.max(abs(law.sum((1, 2, 3)) - 1)) < 2e-12
    return law.max(3).sum((1, 2)) - law.sum(1).max(2).sum(1), law


def controls(w, coef=COEF):
    rows = channels(w, coef)
    recent = channels(w, coef, recent=True)
    ind = channels(w, coef, True)
    skip = np.full(len(w.u), 3)
    return {
        "none": (rows, skip),
        "recent": (recent, np.ones_like(skip)),
        "independent": (ind, a.choice(gains(w, ind))),
    }


def trial(seed, k, n=2048):
    job = Joint(seed, k, n)
    w = job.observe()
    rows = channels(w)
    v = gains(w, rows)
    act = a.choice(v)
    exact, law = enumerate_law(w)
    ref = a.choice(exact)
    assert np.array_equal(act, ref)
    err = float(abs(v - exact).max())
    configs = controls(w)
    configs["memory"] = (rows, act)
    m, _z, cc = a.e.stats(w.z)
    prob = COEF[0, :, None] + COEF[1, :, None] * w.d
    sign = np.maximum(0, abs(prob * cc) - abs(m))
    configs["sign"] = (rows, a.choice(sign))
    for key, factor in (("constant", 0), ("reverse", -1)):
        alt = channels(w, COEF * np.array([[1], [factor]]))
        configs[key] = (alt, a.choice(gains(w, alt)))
    replies = {key: job.ask(i) for key, (_, i) in configs.items()}
    x = job.reveal()
    pred = {
        key: predict(w, row, i, replies[key], x) for key, (row, i) in configs.items()
    }
    pred["direct"] = a.from_law(law, ref, replies["memory"], x)
    return job.score(
        pred,
        err,
        {
            "route": a.counts(act),
            "agreement": [
                int((act != configs["independent"][1]).sum()),
                int((act != configs["sign"][1]).sum()),
            ],
            "value": [float(v.max(0).sum())],
        },
    )


def batch(seed):
    return [0, [trial(seed + 100 * k, k) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
