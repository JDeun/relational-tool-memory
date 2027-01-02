"""Enumerate fixed-request decisions across all sparse Walsh masks."""

import json

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d0
import rtm_repair_memodaydory_claretprion as fit
import rtm_repair_memodaydory_ochreheron as env
import rtm_repair_memodaydory_quartzvireo as a0
import rtm_repair_memodaydory_silverfrancolin as rates

b, z, l, a, h, d, c, f = fit.b, fit.z, fit.l, fit.a, fit.h, fit.d, fit.c, fit.f
N = 16
SEEDS = range(104901001, 104901005)
RATES = np.array([[0.87, 0.78], [0.45, 0.32]])
DUE = np.array([1.0, 0.88, 0.69])
PATHS = (
    (0, 3),
    (3, 2),
    (4, 7),
    (5, 12),
    (14, 0),
    (13, 16),
    (18, 19),
    (21, 20),
    (2, 23),
    (9, 22),
    (10, 24),
    (24, 15),
)


def train(rng):
    rates = (1 + (rng.random((160, 2, 2)) < RATES).sum(0)) / 162

    def rate(v):
        return (1 + (rng.random(1920) < v).sum()) / 1922

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.11),
        1 - 2 * rate(0.105),
        rate(0.31),
        rate(0.19),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.08)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[modes, rng.integers(32, size=n)]
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.31)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.19).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.11), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.105),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.11),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    g = sign * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.08)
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
    simple = [np.tile(a0.S[p > 0], (4, 1)) for p in a0.P]
    weak = np.concatenate([a0.S, simple[1][:16]])
    both = np.repeat(
        a0.S[(a0.S[:, 0] * a0.S[:, 1] == 1) & (a0.S[:, 2] * a0.S[:, 3] == -1)],
        8,
        axis=0,
    )
    return np.stack([*simple, np.tile(a0.S, (2, 1)), weak, both])[
        :, :, rng.permutation(4)
    ]


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def history(rng, wires, u):
    old, g = draw(rng, 80, wires, u)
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


def joint(net, k, event, obs, p):
    q = b.e.posterior(net, event)[1]
    # 16 sign states by 22 laws. Latent device state is marginalized once.
    likelihood = k[f.index(obs)] @ P.T
    base = q[:, :, None] * likelihood[:, d.U] * p[:, None, :]
    base /= base.sum((1, 2), keepdims=True)
    resp = b.t.possible(net, event)
    return (resp.reshape(len(q), 24, 96) @ base).reshape(len(q), 8, 3, 22)


def info(j):
    cond = j / j.sum(2, keepdims=True)
    return (j * np.log2(cond / j.sum(3, keepdims=True))).sum((2, 3))


def reward(net, event, dev, tab):
    post = d.norm(b.e.posterior(net, event)[1] * tab[:, d.U])
    return d0.util.contraction(post, dev.task, net, event, False)[0]


def grade(dev, m):
    truth, side, read = c.query(dev, dev.task)
    ok = c.infer(c.take(m.round(12), dev.task), side, read) == truth
    return [int(ok[:, :, 0].sum()), int(ok[:, :, 1].sum()), int(ok.all(-1).sum())]


def before(net, k, v, g, p):
    idx = f.index(v.sign * (1 - 2 * v.kind[:, None]))
    tab = fit.t.tables(k, p @ P, g)
    # No first or second intervention is sampled here.
    s = d.norm(
        net.prior * (1 + net.params[0] * d.S * v.history[0][:, None, :]).prod(2)
    )[:, b.e.FLIP]
    value = d.norm(s * tab[:, d.U]) @ net.target[b.e.FLIP]
    return [*grade(v, value), float(-np.log(tab[np.arange(len(v.task)), idx]).mean())]


def signed(p, rho, obs):
    return env.coefficients(p, rho) * env.m.W.T[f.index(obs)]


def select4(a):
    k = np.argsort(-abs(a), axis=1, kind="stable")[:, :4]
    return np.eye(11)[k].sum(1)


def tab(a, mask):
    return (1 + (a * mask) @ env.m.W) / 16


def step(net, k, rho, p, dev, obs, event):
    raw = fit.t.tables(k, p @ P, obs)
    act = b.t.choose(event, reward(net, event, dev, raw))
    record = z.execute(dev, event, act)
    q = b.e.posterior(net, record)[1]
    a = signed(p, rho, obs)
    target = b.t.target(net, dev.task)
    val, den = env.contract(q, target, a)
    lab = val.round(12) >= 0
    ref = c.take(b.decode(net, record, raw), dev.task)
    error = float(abs(val[:, -1] - ref).max())
    assert error < 1.0e-10 and np.array_equal(lab[:, -1], ref.round(12) >= 0)
    truth, side, read = c.query(dev, dev.task)
    good = (
        c.infer(np.where(lab, 1, -1), side[:, None], read[:, None]) == truth[:, None]
    ).all(-1)
    top = select4(a)
    idx = ((top[:, None] == env.MASK).all(-1)).argmax(-1)
    assert np.array_equal(top, env.MASK[idx])
    base = good[np.arange(len(dev.task)), idx]
    per = good.sum(2)
    counts = [
        good[:, 0].sum(),
        base.sum(),
        good[:, -1].sum(),
        good.any(1).sum(),
        per.max(1).sum(),
        per[:, :-1].max(1).sum(),
        (lab.any(1) != lab.all(1)).sum(),
        (good.any(1) & ~base).sum(),
    ]
    return (
        evidence(net, k, record, obs),
        np.array(counts),
        per.sum(0),
        error,
        float(den.min()),
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = train(rng)
    k = f.kernel(rho)
    wires = links(rng)
    rows = []
    for u, v in PATHS:
        old, sign = history(rng, wires, u)
        p = prior(net, k, old, sign)
        state = p
        log = []
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs = draw(rng, 16, wires, mode)
            event = start(rng, dev)
            w, _ = rates.scan(state, p, evidence(net, k, event, obs), rates.FIX)
            like, stats, scores, err, den = step(net, k, rho, w, dev, obs, event)
            _, state = rates.scan(state, p, like, rates.FIX)
            log.append((stats, scores, err, den))
        best = int(sum(z[1] for z in log).max())
        row = sum(z[0] for z in log).tolist()
        assert row[3] >= row[4] >= best >= row[2] and row[5] >= row[1]
        rows.append(
            {
                "counts": row + [best],
                "err": max(z[2] for z in log),
                "minimum": min(z[3] for z in log),
            }
        )
    return rows


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
