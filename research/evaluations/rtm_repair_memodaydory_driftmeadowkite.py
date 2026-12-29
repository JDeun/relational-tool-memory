"""Probe whether a standard instrument predicts a new installation."""

import json

import numpy as np
import rtm_repair_memodaydory_brackenhillchat as f
import rtm_repair_memodaydory_ebonyheathtern as s
from rtm_repair_memodaydory_brackenhillchat import a, c, d, e, t

SEEDS = range(172701001, 172701005)


def fixture(rng, sign, steps=8):
    shape = (steps, len(sign))
    m = rng.choice([-0.9, 0.9], shape)
    state = np.where(rng.random(shape) < (1 + m) / 2, 1, -1)
    j = rng.integers(3, size=shape)
    reliability = d.COEF[0, j] + sign * state * d.COEF[1, j]
    code = rng.choice([-1.0, 1.0], shape)
    reply = code * np.where(rng.random(shape) < (1 + reliability) / 2, 1.0, -1.0)
    return m, j, code * reply


def posterior(lik):
    trans = 0.9 * np.eye(3) + 0.1 / 3
    z = np.eye(3)
    for v in lik:
        z = z @ (v[:, :, None] * trans)
    prob = z.sum(1)
    return prob / prob.sum(1, keepdims=True)


def expansion(w, j, y, coef, prob):
    raw = np.zeros((2, len(j)))
    for r, scale in enumerate(f.SIG):
        raw += prob[:, r] * c.expand(w, j, y, coef * np.array([[1], [scale]]))
    return raw


def score(seed, k, n, trained, actual, lik, mu, prob, others, info):
    coef, model = trained
    true = f.shift.orient(d.COEF, actual)
    task = e.Cycle(seed, k, n, true, step=1, size=8)
    w, _, _, act, y, x = s.observe(task, model[0])
    j = np.minimum(act, 2)
    parts = e.channels(x, model, 1)

    def read(z, ind=False, recent=False, response=y):
        op = f.shift.orient(coef, z)
        return c.weights(d.channels(w, op, ind, recent), j, response)

    def vote(weights):
        return t.vote(c.mix(parts, weights))

    raw = read(mu)
    ref = expansion(w, j, y, coef, prob)
    err = max(
        float(abs(prob @ f.SIG - mu).max()), float(abs(np.asarray(raw) - ref).max())
    )
    pred = {
        "memory": vote(raw),
        "direct": vote(ref),
        "independent": vote(read(mu, True)),
        "none": vote(read(mu, response=np.zeros_like(y))),
        "recent": vote(read(mu, recent=True)),
        "fixed": vote(read(np.ones_like(mu))),
        "ignore": vote(read(np.zeros_like(mu))),
        "static": vote(read(f.filter3(lik, 0))),
        "two": vote(read(f.filter3(lik[-2:], 0))),
    }
    for name, z in others.items():
        pred[name] = vote(read(z))
    return c.report(
        x,
        pred,
        err,
        dict(
            route=a.counts(act),
            orientation=[
                int((mu < -0.5).sum()),
                int((abs(mu) <= 0.5).sum()),
                int((mu > 0.5).sum()),
            ],
            **info,
        ),
    )


def trial(seed, k, trained, n=2048):
    old = np.full(2 * n, (1, -1, 0, 1)[k // 2])
    actual = np.full(2 * n, (1, -1, 0, -1)[k // 2])
    rng = np.random.default_rng(seed + 16000)
    lik = f.evidence(fixture(rng, old), trained[0])
    return score(
        seed, k, n, trained, actual, lik, f.filter3(lik), posterior(lik), {}, {}
    )


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
