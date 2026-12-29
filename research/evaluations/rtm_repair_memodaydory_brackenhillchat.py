"""Infer the orientation of shared reliability before selecting a successor."""

import json

import numpy as np
import rtm_repair_memodaydory_rowanfieldwren as e
import rtm_repair_memodaydory_southbankauk as shift
from rtm_repair_memodaydory_rowanfieldwren import a, c, d, g, guard, t

SEEDS = range(171101001, 171101005)
SIG = np.array([-1.0, 0.0, 1.0])


def history(seed, k, n):
    if k < 6:
        return shift.history(seed + 4000, k, n)
    rng = np.random.default_rng(seed + 16000)
    shape = (8, 2 * n)
    means = rng.choice([-0.9, 0.9], shape)
    act = rng.integers(3, size=shape)
    code = rng.choice([-1.0, 1.0], shape)
    reply = code * np.where(rng.random(shape) < (1 + d.COEF[0, act]) / 2, 1.0, -1.0)
    return means, act, code * reply


def evidence(log, coef):
    m, j, b = log
    alpha, delta = coef[:, j]
    return 1 + b[:, :, None] * (alpha[:, :, None] + (delta * m)[:, :, None] * SIG)


def filter3(lik, h=0.1):
    p = np.full(lik.shape[1:], 1 / 3)
    for v in lik:
        p = p * v
        p = (1 - h) * p / p.sum(1, keepdims=True) + h / 3
    return p @ SIG


def direct(lik):
    op = np.broadcast_to(np.eye(3), (lik.shape[1], 3, 3))
    for v in lik:
        op = op @ (v[:, :, None] * (0.9 * np.eye(3) + 0.1 / 3))
    p = op.sum(1)
    return (p @ SIG) / p.sum(1)


def trial(seed, k, trained, n=2048):
    coef, model = trained
    job = e.Cycle(
        seed, k, n, d.COEF * np.array([[1], [(1, -1, -1, 0)[k // 2]]]), step=1, size=8
    )
    lik = evidence(history(seed, k, n), coef)
    mu = filter3(lik)
    ref = direct(lik)
    w, j, y, x = e.observe(job)
    parts = e.channels(x, model, 1)
    pub = g.general(x.x)

    def answer(cc, ind=False, obs=y, recent=False):
        return t.vote(c.mix(parts, c.weights(d.channels(w, cc, ind, recent), j, obs)))

    def protect(cc):
        return guard.guard(pub, answer(cc, True), answer(cc))

    cc = shift.orient(coef, mu)
    base = answer(cc, True)
    alt = shift.orient(coef, ref)
    direct_raw = c.expand(w, j, y, alt)
    err = max(
        float(abs(ref - mu).max()),
        float(abs(np.asarray(c.weights(d.channels(w, cc), j, y)) - direct_raw).max()),
    )
    pred = {
        "memory": protect(cc),
        "direct": guard.guard(pub, answer(alt, True), t.vote(c.mix(parts, direct_raw))),
        "independent": base,
        "dynamic": answer(cc),
        "none": answer(cc, obs=np.zeros_like(y)),
        "recent": answer(cc, recent=True),
    }
    for name, z in {
        "fixed": np.ones_like(mu),
        "reverse": -np.ones_like(mu),
        "ignore": np.zeros_like(mu),
        "static": filter3(lik, 0),
        "two": filter3(lik[-2:], 0),
    }.items():
        pred[name] = protect(shift.orient(coef, z))
    res = c.report(
        x,
        pred,
        err,
        {
            "route": a.counts(j),
            "orientation": [
                int((mu < -0.5).sum()),
                int((abs(mu) <= 0.5).sum()),
                int((mu > 0.5).sum()),
            ],
        },
    )
    assert res["groups"]["independent"][0][3] == 0
    return res


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
