"""Recover directed error kernels with signed evidence from prior experiments."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_oakbaypipit as d
from rtm_repair_memodaydory_oakbaypipit import a, q

SEEDS = range(160901001, 160901005)
DELTA = np.array([0, 1, -1])


class Fit(NamedTuple):
    low: float
    high: float
    kernel: np.ndarray
    switch: float = 0.8


def sample(seed, group, n=8192):
    ch = d.law(group * 4)
    w = d.World(np.random.default_rng(seed + (group + 1) * 10000), n, 8, ch)
    log = w.record()
    agree, _, follows = q.flags(log)
    assert w.calls == 16 * n
    lo = float(np.clip(follows[~agree].mean(), 0.001, 0.48))
    hi = float(np.clip(2 * follows[agree].mean() - lo, lo + 0.001, 0.999))
    g = float(agree.mean())
    matched = (log.mode == w.x.mode) & agree
    z = ((1 - 2 * log.side) * (follows - (hi + lo) / 2) * matched).sum(0) / (
        2 * g * (hi - lo)
    )

    def code(v):
        code = (v - w.answer) % 8
        return np.where(code == 7, 2, code)

    left = code(w.x.left)
    right = code(w.x.right)
    assert max(left.max(), right.max()) <= 2
    freq = np.bincount(left * 3 + right, 1 + z, minlength=9).reshape(3, 3)
    mass = np.maximum(freq, 1.0)
    m = Fit(lo, hi, mass / mass.sum())
    truth = (1 - ch.copy) * np.outer(ch.src, ch.dst) + ch.copy * np.diag(ch.src)
    return m, [
        lo,
        hi,
        g,
        int((z < -1).sum()),
        int((freq < 1).sum()),
        float(abs(m.kernel - truth).sum() / 2),
        m.kernel.tolist(),
    ]


def kernel(m, size):
    K = np.zeros((size, size))
    K[DELTA[:, None], DELTA] = m.kernel
    g = np.arange(size)[:, None]
    y = np.arange(size)
    l = (-y) % size
    r = (g - y) % size
    return np.stack([K[l, r], K[r, l]], 1)


def evidence(m, mat, log):
    agree, distinct, follow = q.flags(log)
    obs = mat.sum(2)[(log.right - log.left) % len(mat)]
    base = np.log(obs[:, :, 0] / obs[:, :, 1])
    extra = np.where(follow, np.log(m.high / m.low), np.log((1 - m.high) / (1 - m.low)))
    return base + np.where(distinct & agree, (1.0 - 2.0 * log.side) * extra, 0.0)


def belief(m, mat, x, log):
    return d.prob(m, x, d.stats(log, evidence(m, mat, log)))


def layer(t, p):
    plus = t[:, 0] + t[:, 1]
    diff = t[:, 0] - t[:, 1]
    return d.norm(np.maximum(0, plus + (2 * p[:, None] - 1) * diff))


def trial(seed, k, m, n=2048):
    rng = np.random.default_rng(seed)
    ch = d.law(k)
    size = d.SIZE[k % 4]
    w = d.World(rng, n, size, ch)
    x = w.x
    log = w.record()
    mat = kernel(m, size)
    t = d.rows(mat, x)
    p = belief(m, mat, x, log)
    z = layer(t, p)
    direct = d.mix(t, p)
    err = float(abs(z - direct).max())
    assert err < 2.0e-12
    np.testing.assert_array_equal(d.vote(z), d.vote(direct))
    sym = m._replace(kernel=(m.kernel + m.kernel.T) / 2)
    ref = d.matrix(ch, size)
    true_p = d.prob(ch, x, d.stats(log, d.terms(ch, ref, log)))
    pred = {
        "memory": d.vote(z),
        "direct": d.vote(direct),
        "remove": d.vote(layer(t, np.full_like(p, 0.5))),
        "invert": d.vote(layer(t, 1 - p)),
        "stay": d.vote(layer(t, belief(m, mat, x, w.record("stay")))),
        "symmetric": d.vote(layer(d.rows(kernel(sym, size), x), p)),
        "truth": d.vote(d.mix(d.rows(ref, x), true_p)),
    }
    pair = (np.arange(size) == x.left[:, None]) | (np.arange(size) == x.right[:, None])
    pred["pair"] = d.vote(np.where(pair, z, -1.0))
    assert w.calls == 32 * n
    np.testing.assert_array_equal(pred["remove"], pred["symmetric"])
    return a.report(
        w.answer,
        np.ones(2 * n, int),
        pred,
        error=err,
        conflict=int((~pair[np.arange(2 * n), pred["memory"]]).sum()),
        changed=int((pred["memory"] != pred["remove"]).sum()),
        tied=int((pred["memory"] != pred["truth"]).sum()),
    )


def batch(seed):
    trained = [sample(seed, g) for g in (0, 1)]
    return [
        [diag for m, diag in trained],
        [trial(seed + k * 100, k, trained[k // 4][0]) for k in a.CASES],
    ]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
