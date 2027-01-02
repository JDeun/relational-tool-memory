"""Shared latent parity inferred from observed, nested event prefixes."""

import json

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d0
import rtm_repair_memodaydory_claretprion as fit
import rtm_repair_memodaydory_quartzvireo as a0

b, z, l, a, h, d, c, f = fit.b, fit.z, fit.l, fit.a, fit.h, fit.d, fit.c, fit.f
N = 16
SEEDS = range(103101001, 103101005)
RATES = np.array([[0.88, 0.81], [0.39, 0.31]])
DUE = np.array([1.0, 0.92, 0.76])
PATHS = (
    (12, 0),
    (1, 13),
    (21, 20),
    (2, 21),
    (14, 15),
    (9, 18),
    (17, 6),
    (6, 7),
    (4, 20),
    (16, 3),
    (20, 19),
    (13, 21),
)


def train(rng):
    rates = (1 + (rng.random((160, 2, 2)) < RATES).sum(0)) / 162

    def rate(v):
        return (1 + (rng.random(1920) < v).sum()) / 1922

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.135),
        1 - 2 * rate(0.095),
        rate(0.29),
        rate(0.16),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.075)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[modes, rng.integers(8, size=n)]
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.29)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.16).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.135), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.095),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.135),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    g = sign * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.075)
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


def trial(seed, reps=8):
    rng = np.random.default_rng(seed)
    net, rho = train(rng)
    k = f.kernel(rho)
    wires = links(rng)
    names = ("current", "information", "mix")
    out = {name: [] for name in names}
    weights = {name: [] for name in names}
    n = reps * 32
    errors = []
    odd = []
    for i in range(22):
        v, g = draw(rng, n, wires, i)
        e = start(rng, v)
        w = np.full((n, 22), 1 / 22)
        jointp = joint(net, k, e, g, w)
        mi = info(jointp)
        tab = fit.t.tables(k, w @ P, g)
        score = reward(net, e, v, tab)
        rates = jointp[:, :, :, 12:14]
        rates = rates / rates.sum(2, keepdims=True)
        tv = abs(rates[:, :, :, 0] - rates[:, :, :, 1]).sum(-1) / 2
        allow = np.arange(8)[None, :] // 2 != e.i[:, None] // 2
        nat = f.evidence(b.e.posterior(net, e)[0], g, k) @ P.T
        assert np.allclose(nat[:, 12], nat[:, 13])
        odd.append([int((tv[allow] > 1e-12).sum()), float(tv[allow].max())])
        for name, val in zip(names, (score, mi, score + 0.1 * mi), strict=True):
            act = b.t.choose(e, val)
            rec = z.execute(v, e, act)
            post = evidence(net, k, rec, g)
            pred = jointp[np.arange(n), act, rec.z + 1]
            errors.append(float(abs(d.norm(post) - d.norm(pred)).max()))
            hits = grade(v, b.decode(net, rec, tab))
            out[name].append(
                [
                    *hits,
                    int((act != b.t.choose(e, score)).sum()),
                    float(mi[np.arange(n), act].sum()),
                ]
            )
            weights[name].append(infer(post.reshape(reps, 32, 22)))
    v, g = draw(rng, 22 * reps * 16, wires, np.repeat(np.arange(22), reps * 16))
    future = {}
    for name, items in weights.items():
        w = np.repeat(np.vstack(items), 16, axis=0)
        future[name] = before(net, k, v, g, w)
        future[name + "_other"] = before(net, k, v, g, np.roll(w, 16 * reps, axis=0))
    future["reset"] = before(net, k, v, g, np.full_like(w, 1 / 22))
    assert max(errors) < 1e-11
    return {
        "current": {name: np.sum(rows, 0).tolist() for name, rows in out.items()},
        "future": future,
        "error": max(errors),
        "odd": [sum(row[0] for row in odd), max(row[1] for row in odd)],
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
