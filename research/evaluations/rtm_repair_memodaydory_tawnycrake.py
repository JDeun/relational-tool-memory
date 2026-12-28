"""First observe a forced action, then score possible probes without their outcomes."""

import json

import numpy as np
import rtm_repair_memodaydory_shadowchat as s

h, e, f, d, c = s.h, s.e, s.f, s.d, s.c
SEEDS = range(90901001, 90901006)
RATES = np.array([[0.79, 0.74], [0.39, 0.31]])
DUE = np.array([1.0, 0.86, 0.69])
PATHS = h.PATHS + ((6, 6), (7, 7))


def train(rng):
    rates = (1 + (rng.random((144, 2, 2)) < RATES).sum(0)) / 146

    def rate(v):
        return (1 + (rng.random(1728) < v).sum()) / 1730

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.235),
        1 - 2 * rate(0.135),
        rate(0.315),
        rate(0.185),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.15)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[np.minimum(modes, 5)]
    r = np.where(modes[:, None] > 5, 1, r)
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.315)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.185).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.235), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.135),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.235),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    src = np.where(modes[:, None] == 6, np.roll(sign, 1, axis=1), sign)
    src *= np.where(modes[:, None] == 7, 1 - 2 * b[:, None], 1)
    g = np.where(
        r == 0,
        c.drawsign(rng, shape),
        src * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.15),
    )
    return v, g


def start(rng, v):
    n = len(v.task)
    i = rng.integers(4, size=n)
    j = (i + rng.integers(1, 4, size=n)) % 4
    return f.p.Event(
        v.history,
        2 * i,
        c.observe(v, 2 * i),
        2 * j + 1,
        np.full(n, c.CANCEL),
        DUE[v.task[:, 0]],
    )


def execute(v, r, j):
    assert np.all(r.i // 2 != j // 2)
    return r._replace(j=j, z=c.observe(v, j, r.due))


def past(rng, wires, a, b):
    cut = int(rng.integers(9, 40))
    v, g = draw(rng, 48, wires, np.where(np.arange(48) < cut, a, b))
    return v, g, start(rng, v)


def future(rng, wires, b, n):
    v, g = draw(rng, n, wires, b)
    return v, g, start(rng, v)


def experiment(rng, m, k, wires, a, b, n):
    old, g, r = past(rng, wires, a, b)
    done = execute(old, r, r.j)
    w = s.trust(m, k, done, g)
    return w, *future(rng, wires, b, n)


def possible(m, r):
    rate = m.rate[e.FLIP].T[None] * r.due[:, None, None]
    mu = m.probe[e.FLIP].T[None]
    return np.stack([rate * (1 - mu) / 2, 1 - rate, rate * (1 + mu) / 2], 2)


def target(m, q):
    return m.target[e.FLIP].T[3 * np.arange(4) + q].transpose(0, 2, 1)


def mass(t, g, tab):
    return d.norm(t * tab[15 ^ f.index(g)[:, None] ^ d.U])


def utility(post, q, m, probs):
    v = (post[:, None, :] * probs.reshape(len(post), 24, 96)) @ target(m, q)
    return 0.935 * (0.5 + abs(v).reshape(len(q), 8, 3, 4).sum((2, 3)) / 8)


def mi(joint):
    pr = joint.sum(2, keepdims=True)
    py = joint.sum(3, keepdims=True)
    return (
        joint * np.log(np.maximum(joint, 1e-100) / np.maximum(pr * py, 1e-100))
    ).sum((2, 3))


def quantities(t, g, k, w, probs):
    n = len(t)
    sums = (probs * t[:, None, None, :]).reshape(n, 24, 6, 16).sum(2)
    z = (sums @ k[f.index(g)]).reshape(n, 8, 3, 81) * w
    return z / z.sum((2, 3), keepdims=True)


def choose(r, values):
    allowed = np.arange(8)[None, :] // 2 != r.i[:, None] // 2
    return np.where(allowed, values.round(12), -np.inf).argmax(1)


def verify(m, k, w, v, g, r):
    t = e.posterior(m, r)[1]
    probs = possible(m, r)
    post = mass(t, g, s.table(k, w))
    value = utility(post, v.task, m, probs)
    joint = quantities(t, g, k, w, probs)
    info = mi(joint)
    assert info.min() > -1.0e-12
    err = 0.0
    for i in range(2):
        uw = t[i, :, None] * k[f.index(g)[i], d.U] * w
        uw /= uw.sum()
        for a in range(8):
            if a // 2 == r.i[i] // 2:
                continue
            vals = 0.0
            for j, y in enumerate((-1, 0, 1)):
                lk = d.likelihood(m, np.array([a]), np.array([y]), r.due[i])[0, e.FLIP]
                z = uw * lk[:, None]
                err = max(err, abs(z.sum(0) - joint[i, a, j]).max())
                vals += abs(z.sum(1) @ target(m, v.task[i : i + 1])[0]).sum()
            err = max(err, abs(0.935 * (0.5 + vals / 8) - value[i, a]))
    assert err < 1e-11
    best = choose(r, value)
    return [
        float(err),
        int((best != choose(r, info)).sum()),
        int((best != choose(r, utility(t, v.task, m, probs))).sum()),
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    m, rho = train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [verify(m, k, *experiment(rng, m, k, wires, a, b, 40)) for a, b in PATHS]


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
