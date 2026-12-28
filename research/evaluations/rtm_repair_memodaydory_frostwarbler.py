"""Marginalize a shared mechanism and a common fault before learning cue polarity."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_pepperhawk as p

d, c = p.d, p.c
SEEDS = range(88101001, 88101007)
R = np.array(list(product((-1, 0, 1), repeat=4)))
S = d.S[:16]
RATE = np.array(
    [
        [[0.88, 0.29], [0.33, 0.84], [0.64, 0.49]],
        [[0.47, 0.21], [0.23, 0.52], [0.27, 0.32]],
    ]
)
DUE = np.array([1.0, 0.79, 0.67])


def train(rng):
    rates = (1 + (rng.random((128, 2, 3, 2)) < RATE).sum(0)) / 130

    def freq(v):
        return (1 + (rng.random(1536) < v).sum()) / 1538

    model = d.model(
        rates, 1 - 2 * freq(0.26), 1 - 2 * freq(0.16), freq(0.28), freq(0.20)
    )
    return model, 1 - 2 * freq(0.18)


def links(rng):
    return np.array(
        [[1] * 4, [0] * 4, [-1] * 4, [1, 0, 1, 0], [1, -1, -1, 0], [-1, 1, 0, 1]]
    )[:, rng.permutation(4)]


def draw(rng, n, relation, err=0.18):
    shape = n, 4
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.28)
    k = rng.integers(3, size=n)
    b = (rng.random(n) < 0.20).astype(int)
    op = rng.integers(2, size=shape)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.26), c.drawsign(rng, shape)
    )
    t = c.clamp(
        k[:, None],
        sign * c.drawsign(rng, shape, 0.16),
        c.drawsign(rng, shape),
        op,
        c.drawsign(rng, shape),
    )
    hist = a.prod(-1), op, t.prod(-1)
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.16),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATE[b, k],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.26),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.08),
    )
    task = rng.integers(3, size=shape)
    dev = c.Device(sign, k, b, hist, drive, task, np.zeros(n), end)
    cue = np.where(
        relation == 0,
        c.drawsign(rng, shape),
        sign * relation * c.drawsign(rng, shape, err),
    )
    return dev, cue


def log(dev):
    i, j = p.choices(dev.history)
    due = DUE[dev.task[:, 0]]
    return p.Event(dev.history, i, c.observe(dev, i), j, c.observe(dev, j, due), due)


def index(cue):
    return (cue > 0) @ np.array([1, 2, 4, 8])


def kernel(rho):
    return (
        (1 + rho * S[:, None, None, :] * S[None, :, None, :] * R[None, None, :, :]) / 2
    ).prod(3)


def table(post):
    return post.reshape(len(post), 6, 16).sum(1)


def evidence(post, obs, kernel):
    return np.einsum("ij,ijk->ik", table(post), kernel[index(obs)])


def score(post, obs, kernel, weights, model):
    h = (kernel.reshape(256, 81) @ weights.T).reshape(16, 16, -1)
    a = post.reshape(len(post), 6, 16)
    t = model.target.reshape(6, 16, 12)
    numer = np.einsum("nks,ksj->nsj", a, t)
    x = h[index(obs)]
    return (
        np.einsum("nsj,nsl->lnj", numer, x)
        / np.einsum("ns,nsl->ln", table(post), x)[:, :, None]
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    model, rho = train(rng)
    ker = kernel(rho)
    assert np.max(abs(ker.sum(0) - 1)) < 1e-12
    out = []
    for q in links(rng):
        v, g = draw(rng, 64, q)
        rec = log(v)
        assert (rec.i // 2 != rec.j // 2).all()
        prior = d.posterior(model, rec.hist)
        raw = p.h.raw(model, prior, rec[1:])
        after = d.norm(raw)
        old, new = [evidence(s, g, ker) for s in (prior, after)]
        pred = score(after, g, ker, np.eye(81), model)
        assert np.max(abs(pred[40] - after @ model.target)) < 1e-12
        err = 0.0
        for j in range(4):
            likelihood = ((1 + rho * d.S[:, None, :] * g[j] * R[None, :, :]) / 2).prod(
                -1
            )
            joint = raw[j, :, None] * likelihood
            direct = joint.sum(0) / (prior[j] @ likelihood)
            err = max(
                err,
                abs(direct - raw[j].sum() * new[j] / old[j]).max(),
                abs(d.norm(joint.T) @ model.target - pred[:, j, :]).max(),
            )
        assert err < 1e-12
        out.append(
            [
                float(err),
                int(abs(rec.y).sum()),
                int(abs(rec.z).sum()),
                int((pred[40] * pred[80] < 0).sum()),
            ]
        )
    return out


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
