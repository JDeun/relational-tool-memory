"""Only actual intervention outcomes break this orientation symmetry."""

import json

import numpy as np
import rtm_repair_memodaydory_heatherteal as h

f, p, d, c = h.f, h.p, h.d, h.c
SEEDS = range(88501001, 88501025)
RATES = f.RATE[:, :2].mean(1)
FLIP = 16 * (d.B * 3 + d.K) + np.where(d.K == 1, 15 - d.U, d.U)


def train(rng):
    rates = (1 + (rng.random((128, 2, 2)) < RATES).sum(0)) / 130

    def freq(v):
        return (1 + (rng.random(1536) < v).sum()) / 1538

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * freq(0.26),
        1 - 2 * freq(0.16),
        freq(0.28),
        freq(0.2),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * freq(0.18)


def draw(rng, n, relation):
    shape = n, 4
    s = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.28)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.20).astype(int)
    a = c.natural(k[:, None], s * c.drawsign(rng, shape, 0.26), c.drawsign(rng, shape))
    hist = (a.prod(-1),)
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.16),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.26),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.08),
    )
    dev = c.Device(s, k, b, hist, drive, rng.integers(3, size=shape), np.zeros(n), end)
    cue = np.where(
        relation == 0,
        c.drawsign(rng, shape),
        s * (1 - 2 * k[:, None]) * relation * c.drawsign(rng, shape, 0.18),
    )
    return dev, cue


def log(rng, v):
    n = len(v.task)
    i = rng.integers(4, size=n)
    j = (i + rng.integers(1, 4, size=n)) % 4
    due = f.DUE[v.task[:, 0]]
    return p.Event(
        v.history,
        2 * i,
        c.observe(v, 2 * i),
        2 * j + 1,
        c.observe(v, 2 * j + 1, due),
        due,
    )


def posterior(m, r, mode="all"):
    natural = m.prior * (1 + m.params[0] * d.S * r.hist[0][:, None, :]).prod(2)
    prior = d.norm(natural)
    return prior[:, FLIP], d.read(m, prior, r[1:], mode)[:, FLIP]


def likelihood(m, k, r, g, mode="all"):
    return f.evidence(posterior(m, r, mode)[1], g, k)


def first(r):
    return r._replace(z=np.full_like(r.z, c.CANCEL))


def beliefs(m, k, r, g):
    a = f.evidence(posterior(m, r)[0], g, k)
    b = likelihood(m, k, r, g)
    t = likelihood(m, k, r, g, "arrival")
    assert max(abs(a - a[:, ::-1]).max(), abs(t - t[:, ::-1]).max()) < 1e-13
    w = h.policies(a, b)
    w.update(timing=h.change(t), first=h.change(likelihood(m, k, first(r), g)))
    return w, int((abs(b - b[:, ::-1]).max(1) > 1e-10).sum())


def predict(m, k, r, g, w):
    post = posterior(m, r)[1]
    model = m._replace(target=m.target[FLIP])
    z = f.score(post, g, k, np.stack(list(w.values())), model)
    return dict(zip(w, z, strict=True))


def ledger(rng, a, b):
    cut = int(rng.integers(8, 41))
    v, g = draw(rng, 48, np.where((np.arange(48) < cut)[:, None], a, b))
    return log(rng, v), g, cut


def assess(rng, m, k, a, b):
    r, g, cut = ledger(rng, a, b)
    w, n = beliefs(m, k, r, g)
    w["oracle"] = h.one(b)
    v, obs = draw(rng, 192, b)
    z = predict(m, k, log(rng, v), obs, w)
    return {"scores": h.grade(v, z), "cut": cut, "distinguished": n}


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = train(rng)
    k = f.kernel(rho)
    links = f.links(rng)
    return [assess(rng, m, k, links[i], links[j]) for i, j in h.PATHS]


def study(seeds=SEEDS):
    return h.report([trial(s) for s in seeds], seeds)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
