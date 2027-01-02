"""Skip decisions with a common winner. Protect the public name on selected reports."""

import json

import numpy as np
import rtm_repair_memodaydory_juniperbanktern as a

SEEDS = range(168301001, 168301005)


def stable(w):
    fixed = np.ones(len(w.u), bool)
    plus = fixed.copy()
    for x in a.SIGNS:
        t, s = a.terms(w, x)
        positive = t - abs(s * w.d) >= 0
        fixed &= positive | (t + abs(s * w.d) < -a.TOL)
        plus &= positive
    return plus, fixed


def gains(w, safe=False):
    m, z, c = a.e.stats(w.z)
    v = np.zeros_like(z)
    for x in a.SIGNS:
        t, s = a.terms(w, x)
        raw = t + s * w.d * m
        prob = t * z + s * w.d * c
        benefit = np.maximum(0, abs(a.G * prob) - abs(raw)) * 0.25
        if safe:
            benefit[:, raw >= -a.TOL] = 0
        v += benefit
    return v


def select(w, safe=False):
    plus, fixed = stable(w)
    ix = np.flatnonzero(~fixed)
    val = gains(a.view_at(w, ix), safe)
    act = np.full(len(fixed), 3)
    act[ix] = a.choice(val)
    return act, ix, [int(plus.sum()), int(fixed.sum()), int((act < 3).sum())]


def predict(w, x, act, reply, ix, safe=False):
    y = a.decide(w, x, 0.0)
    sub = a.view_at(w, ix)
    beta = a.posterior(sub.z, act[ix], reply[ix])
    out = a.decide(sub, x[ix], beta)
    if safe:
        out = np.maximum(out, a.decide(sub, x[ix], a.e.stats(sub.z)[0]))
    y[ix] = out
    return y


def last(w, reply):
    r = a.a.values(w.z)[1]
    return (r + a.G * reply) / (1 + a.G * reply * r)


def trial(seed, k, n=2048):
    job = a.Task(seed, k, n)
    w = job.observe()
    act, ix, info = select(w, True)
    dyn, _, other = select(w)
    exact = gains(w, True)
    assert np.array_equal(act, a.choice(exact))
    np.testing.assert_array_equal(dyn, a.choice(a.values(w)[1]))
    y = job.ask(act)
    z = job.ask(dyn)
    q = job.ask(np.ones_like(act))
    x = job.reveal()
    base = a.decide(w, x, a.e.stats(w.z)[0])
    unrestricted = predict(w, x, dyn, z, ix)
    dense = a.decide(w, x, a.posterior(w.z, dyn, z))
    assert np.array_equal(dense, unrestricted)
    full = np.maximum(base, a.decide(w, x, a.posterior(w.z, act, y)))
    protected = predict(w, x, act, y, ix, True)
    assert np.all(protected >= base)
    pred = {
        "memory": protected,
        "direct": full,
        "dynamic": unrestricted,
        "post": np.maximum(base, dense),
        "recent": a.decide(w, x, last(w, q)),
        "none": base,
    }
    v = a.values(w)[1]
    err = float(abs(v - gains(w)).max())
    return job.score(pred, err, {"gate": info, "all": other, "route": a.counts(act)})


def batch(seed):
    return [0, [trial(seed + 100 * k, k) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
