"""Predict whether a verified order can be retained over an independent transfer interval."""

import json

import numpy as np
import rtm_repair_memodaydory_hazelgroveprinia as fit
from rtm_repair_memodaydory_hazelgroveprinia import a, b, m, t, v
from rtm_repair_memodaydory_mistfordfinch import d, i

SEEDS = range(164901001, 164901005)
RATES = (0.0, 0.02, 0.1, 0.3, 0.5, 0.0, 0.02, 0.1)


def calibrate(seed, h):
    log, _ = t.history(np.random.default_rng(seed + 12000), 64, h, v.MODELS)
    return fit.fit(log.ask(True))


def retention(p):
    return np.clip(0.1 + 0.9 * p, 1e-6, 1 - 1.0e-6)


class Snapshot:
    def __init__(self, seed, n, size, h, transfer=0, L=16):
        rng = np.random.default_rng(seed)
        self.history, state = t.history(rng, n, h, v.MODELS, L)
        self.t = t.episode(rng, n, size, 0.0)
        self._law = (
            np.full(2 * n, 0.55)
            if transfer == 1
            else 0.1 + 0.9 * (1 - state if transfer == 2 else state)
        )
        self._order = np.where(
            (rng.random(2 * n) < self._law)[:, None],
            np.arange(size),
            i.perm(rng, 2 * n, size),
        )

    def observe(self):
        x = self.t
        x.observe()

        def rename(y):
            return i.gather(self._order, y)

        x.w.x = x.x = x.x._replace(left=rename(x.x.left), right=rename(x.x.right))
        x.w.answer = rename(x.w.answer)
        return self.history.ask(True)


def internal(parts, p):
    x, y = parts
    h = retention(p)[:, None]
    return np.maximum(0, y * (1.0 - h) + x * h)


def mix(parts, w):
    x, y = parts
    r = w[:, None]
    return r * x + (1 - r) * y


def trial(seed, k, model, n=2048):
    h = RATES[k]
    rate, gamma = calibrate(seed, h)
    job = Snapshot(seed, n, 8, h, 0 if k < 5 else 1 if k == 5 else 2)
    r = m.odds(job.observe(), g=gamma)
    x = job.t
    v0, p, _, u = b.features(x, model)
    parts = b.channels(x.x, x.inv, model[2].kernel, v0, p, u).transpose(1, 0, 2)
    w = m.filter_state(r, rate)
    raw = internal(parts, w)
    ref = mix(parts, retention(m.direct(r, rate)))
    err = float(abs(d.norm(raw) - d.norm(ref)).max())
    assert err < 2.0e-12
    out = {"memory": t.vote(raw), "direct": t.vote(ref)}
    np.testing.assert_array_equal(out["memory"], out["direct"])
    rates = {
        "last": m.filter_state(r[-1:], 0.0),
        "four": m.filter_state(r[-4:], 0.0),
        "fixed": m.filter_state(r, 0.0),
        "reverse": 1 - w,
        "flat": np.full_like(w, 0.5),
    }
    for label, z in rates.items():
        out[label] = t.vote(mix(parts, retention(z)))
    out["oracle"] = t.vote(mix(parts, np.clip(job._law, 1e-6, 1 - 1.0e-6)))
    old, new = parts
    normalized = np.where(old.sum(1, keepdims=True) > 0, old, new)
    out["output"] = t.vote(mix((d.norm(normalized), d.norm(new)), retention(w)))
    return x.evaluate(
        out,
        error=err,
        params=[rate, gamma],
        tied=int((old.sum(1) == 0).sum()),
        conflict=int((out["memory"] != out["oracle"]).sum()),
        changed=int((out["memory"] != out["flat"]).sum()),
    )


def batch(seed):
    model = b.fit(seed)
    return [0, [trial(seed + 100 * k, k, model) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
