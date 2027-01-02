"""Compute future answer utility before seeing either deployment report."""

import json

import numpy as np
import rtm_repair_memodaydory_amberswift as a
import rtm_repair_memodaydory_pepperhawk as p

d, c = p.d, p.c
SEEDS = range(85501001, 85501007)
PRIOR = np.array([0.50, 0.25, 0.25])
GOOD = 0.925


def design(rng, net, n=32):
    v = p.draw(rng, n).dev
    q = v.task
    i, j = p.choices(v.history)
    return d.posterior(net, v.history), q, i, j, p.DUE[q[:, 0]]


def make(models, pack):
    s, q, i, j, due = pack
    n = len(i)
    idx = 3 * np.arange(4) + q
    t = models[0].target.T[idx].transpose(0, 2, 1)
    signed = []
    likelihood = []
    for net in models:
        l = np.stack([d.likelihood(net, i, i * 0 + y, 1.0) for y in c.Y], 1)
        r = np.stack([d.likelihood(net, j, j * 0 + z, due) for z in c.Y], 1)
        mass = s[:, None, None, :] * l[:, :, None] * r[:, None]
        signed.append((mass.reshape(n, 9, -1) @ t).ravel())
        likelihood.append(np.repeat(mass.sum(-1), 4).ravel())
    return np.stack(signed) * (GOOD / (8 * n)), np.stack(likelihood) * (GOOD / (8 * n))


def value(table, weights):
    return abs(weights @ table).sum(-1)


def benefit(table, w, r):
    base = value(table, w)
    yes = (w[:, None] * r).T
    no = w - yes
    delta = value(table, yes) + value(table, no) - base
    limit = w @ abs(table).sum(1) - base
    return delta, float(limit)


def info(r, w):
    return a.gain(r, w)


def best(table, w, r):
    v, _ = benefit(table, w, r)
    mask = v.round(13) == v.round(13).max()
    return int(np.where(mask, info(r, w), -1.0).argmax())


def brute(models, pack):
    s, q, i, j, due = pack
    n = len(i)
    out = []
    for net in models:
        alternatives = []
        for y in c.Y:
            for z in c.Y:
                record = i, i * 0 + y, j, j * 0 + z, due
                mass = p.h.raw(net, s, record)
                post = d.norm(mass)
                mean = c.take(post @ net.target, q)
                pairs = np.stack([1 + mean, 1 - mean], -1)
                alternatives.append(pairs * mass.sum(1)[:, None, None])
        out.append(np.stack(alternatives, 1).reshape(-1, 2))
    return np.stack(out) * (GOOD / (8 * n))


def trial(seed):
    rng = np.random.default_rng(seed)
    net = p.train(rng)
    r = p.h.maps(net).reshape(3, 12)
    models = p.hypotheses(net)
    panel = design(rng, net)
    table, mass = make(models, panel)
    raw = brute(models, panel)
    error = float(abs(np.stack((mass + table, mass - table), -1) - raw).max())
    assert np.allclose(mass.sum(1), GOOD / 2, rtol=0, atol=1.0e-12)

    def direct(w):
        return (w @ raw.reshape(3, -1)).reshape(-1, 2).max(1).sum()

    stats = []
    for w in [PRIOR, np.ones(3) / 3, *(np.eye(3) * 0.97 + 0.01)]:
        delta, limit = benefit(table, w, r)
        done = direct(w)
        exact = np.array([direct(w * u) + direct(w * (1 - u)) - done for u in r.T])
        error = max(error, float(abs(delta - exact).max()))
        assert (
            delta.min() >= -1.0e-11
            and delta.max() <= limit + 1.0e-11
            and limit <= 1 - w.max() + 1.0e-11
        )
        k = info(r, w).argmax()
        v = best(table, w, r)
        stats.append([int(v != k), float(delta[v] - delta[k]), limit])
    assert error < 1.0e-11
    return {"error": error, "stats": stats}


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
