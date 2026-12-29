"""Train a direction-conditioned operator with one shared set of nine weights."""

import json

import numpy as np
import rtm_repair_memodaydory_firhavenrail as e
from rtm_repair_memodaydory_firhavenrail import a, d, q

SEEDS = range(161101001, 161101005)


def soft(z):
    x = np.exp(z - z.max())
    return x / x.sum()


def data(seed, group, n=8192):
    w = d.World(
        np.random.default_rng(seed + (group + 1) * 10000), n, 8, d.law(group * 4)
    )
    log = w.record()
    agree, _, follow = q.flags(log)
    lo = float(np.clip(follow[~agree].mean(), 0.001, 0.48))
    hi = float(np.clip(2 * follow[agree].mean() - lo, lo + 0.001, 0.999))
    sign = (1 - 2 * log.side) * (follow - (hi + lo) / 2)
    score = np.where((log.mode == w.x.mode) & agree, sign, 0.0).sum(0) / (
        2 * agree.mean() * (hi - lo)
    )

    def code(v):
        off = (v - w.answer) % 8
        return np.where(off == 7, 2, off)

    i, j = code(w.x.left), code(w.x.right)
    ij = 3 * i + j
    ji = 3 * j + i
    counts = np.maximum(1.0, np.bincount(ij, 1 + score, minlength=9))
    base = e.Fit(lo, hi, (counts / counts.sum()).reshape(3, 3))
    p = e.belief(base, e.kernel(base, 8), w.x, log)
    assert w.calls == 16 * n
    return base, (ij, ji, p)


def responsibility(k, batch):
    ij, ji, p = batch
    left = p * k[ij]
    mass = left + (1 - p) * k[ji]
    r = left / mass
    weight = (
        np.bincount(ij, r, minlength=9) + np.bincount(ji, 1 - r, minlength=9)
    ) / len(p)
    return float(-np.log(mass).mean()), weight


def train(seed, g, kind="memory", n=8192):
    base, batch = data(seed, g, n)
    k = base.kernel.ravel()
    z = np.log(k)
    mean = var = 0.0
    losses = []
    for step in range(1, 25):
        loss, w = responsibility(k, batch)
        losses.append(loss)
        if kind == "count":
            k = w
        else:
            grad = k - w
            mean = 0.9 * mean + 0.1 * grad
            var = 0.999 * var + 0.001 * grad**2
            z -= (
                0.025
                * (mean / (1 - 0.9**step))
                / (np.sqrt(var / (1 - 0.999**step)) + 1.0e-8)
            )
            k = soft(z)
    losses.append(responsibility(k, batch)[0])
    assert np.all(k > 0) and abs(k.sum() - 1) < 2.0e-12
    return base, base._replace(kernel=k.reshape(3, 3)), [losses[0], losses[-1]]


def trial(seed, k, models, n=2048):
    base, m, em = models
    size = d.SIZE[k % 4]
    truth = d.law(k)
    w = d.World(np.random.default_rng(seed), n, size, truth)
    x = w.x
    log = w.record()
    p = e.belief(base, e.kernel(base, size), x, log)
    t = d.rows(e.kernel(m, size), x)
    ref = d.matrix(truth, size)
    ideal = d.prob(truth, x, d.stats(log, d.terms(truth, ref, log)))
    z = e.layer(t, p)
    direct = d.mix(t, p)
    err = float(abs(z - direct).max())
    assert err < 2e-12
    pred = {
        "memory": d.vote(z),
        "direct": d.vote(direct),
        "count": d.vote(d.mix(d.rows(e.kernel(em, size), x), p)),
        "moment": d.vote(d.mix(d.rows(e.kernel(base, size), x), p)),
        "output": d.vote(d.mix(d.norm(t), p)),
        "truth": d.vote(d.mix(d.rows(ref, x), ideal)),
        "remove": d.vote(e.layer(t, np.full_like(p, 0.5))),
        "invert": d.vote(e.layer(t, 1 - p)),
    }
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    pair = (x.left[:, None] == np.arange(size)) | (x.right[:, None] == np.arange(size))
    pred["pair"] = d.vote(np.where(pair, z, -1.0))
    assert w.calls == 16 * n
    return a.report(
        w.answer,
        np.ones(2 * n, int),
        pred,
        error=err,
        changed=int((pred["memory"] != pred["remove"]).sum()),
        tied=int((pred["memory"] != pred["count"]).sum()),
        conflict=int((~pair[np.arange(2 * n), pred["memory"]]).sum()),
    )


def batch(seed):
    models = []
    data = []
    for g in (0, 1):
        base, m, h = train(seed, g)
        _, em, l = train(seed, g, "count")
        models.append((base, m, em))
        data.append([h, l, m.kernel.tolist(), em.kernel.tolist()])
    return [data, [trial(seed + 100 * k, k, models[k // 4]) for k in a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
