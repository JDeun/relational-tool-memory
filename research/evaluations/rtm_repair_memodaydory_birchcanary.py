"""Shared latent parity inferred from observed, nested event prefixes."""

import json

import numpy as np
import rtm_repair_memodaydory_claretprion as fit
import rtm_repair_memodaydory_quartzvireo as a0

b, z, l, a, h, d, c, f = fit.b, fit.z, fit.l, fit.a, fit.h, fit.d, fit.c, fit.f
N = 16
SEEDS = range(101701001, 101701005)
RATES = np.array([[0.91, 0.84], [0.41, 0.33]])
DUE = np.array([1.0, 0.94, 0.71])
PATHS = (
    (0, 12),
    (12, 1),
    (20, 21),
    (1, 20),
    (15, 14),
    (18, 6),
    (8, 13),
    (5, 4),
    (21, 3),
    (2, 19),
    (17, 20),
    (20, 12),
)


def train(rng):
    rates = (1 + (rng.random((160, 2, 2)) < RATES).sum(0)) / 162

    def rate(v):
        return (1 + (rng.random(1920) < v).sum()) / 1922

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.125),
        1 - 2 * rate(0.115),
        rate(0.32),
        rate(0.135),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.085)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[modes, rng.integers(8, size=n)]
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.32)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.135).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.125), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.115),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.125),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.055),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    g = sign * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.085)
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


def links(rng):
    return np.array([a0.S[p > 0] for p in a0.P])[:, :, rng.permutation(4)]


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def history(rng, wires, u):
    old, g = draw(rng, 64, wires, u)
    pre = start(rng, old)
    return z.execute(old, pre, pre.j), g


def batch(system, rng, mode):
    base, _head, D, _net, _rho, _k, wires = system
    v, obs = draw(rng, N, wires, mode)
    event = start(rng, v)
    x, _ = l.extended(rng, obs, 8)
    trunk = base.layer(x, 0)
    cue = (trunk[:, -1] @ D).sign()
    x = base.layer(trunk, 1)
    args, plain = a.layer_inputs(base, x)
    return v, obs, event, x, cue, args, plain


# Rows over all 81 relations, with nonzero mass on the 16 binary ones.
P = a0.P @ (a0.S[:, None, :] == f.R).all(-1)


def evidence(net, k, event, obs):
    return b.e.likelihood(net, k, event, obs) @ P.T


def infer(rows):
    score = np.log(rows).sum(-2)
    raw = np.exp(score - score.max(-1, keepdims=True))
    return raw / raw.sum(-1, keepdims=True)


def prior(net, k, event, obs):
    return infer(evidence(net, k, event, obs))


def trial(seed, reps=16):
    rng = np.random.default_rng(seed)
    net, rho = train(rng)
    k = f.kernel(rho)
    wires = links(rng)
    counts = np.zeros((3, 3, 3, 2))
    laws = []
    for i in range(22):
        v, g = draw(rng, 256 * reps, wires, i)
        pre = start(rng, v)
        full = z.execute(v, pre, pre.j)
        nat = f.evidence(b.e.posterior(net, pre)[0], g, k) @ P.T
        assert np.allclose(nat[:, 12:20], 1 / 16)
        seq = np.stack(
            (nat, evidence(net, k, pre, g), evidence(net, k, full, g))
        ).reshape(3, reps, 256, 22)
        post = np.stack([infer(seq[:, :, :end]) for end in (16, 64, 256)])
        laws.append(post[-1, -1])
        target = np.where((P[:, fmap(wires[i])] > 0).all(1))[0].item()
        order = len(a0.RULES[target][0]) - 2
        counts[:, :, order, 0] += (post.round(12).argmax(-1) == target).sum(-1)
        counts[:, :, order, 1] -= np.log(post[..., target]).sum(-1)
    laws = np.vstack(laws)
    new, obs = draw(rng, 22 * reps, wires, np.repeat(np.arange(22), reps))
    goal = f.index(new.sign * (1 - 2 * new.kind[:, None]))
    flip = (np.arange(len(laws)) + reps) % len(laws)

    def score(w):
        tab = fit.t.tables(k, w @ P, obs)
        return float(-np.log(tab[np.arange(len(goal)), goal]).mean())

    return {
        "counts": counts.tolist(),
        "transfer": [score(w) for w in (laws, laws[flip], np.full_like(laws, 1 / 22))],
    }


def fmap(rows):
    return (rows[:, None, :] == f.R).all(2).argmax(1)


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
