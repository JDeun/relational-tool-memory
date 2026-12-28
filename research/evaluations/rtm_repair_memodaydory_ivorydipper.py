"""Screen exact actions and answers under null, single and coexisting laws."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d0
import rtm_repair_memodaydory_claretprion as fit
import rtm_repair_memodaydory_ochreheron as env
import rtm_repair_memodaydory_quartzvireo as a0
import rtm_repair_memodaydory_snowavocet as margin

b, z, l, a, h, d, c, f = fit.b, fit.z, fit.l, fit.a, fit.h, fit.d, fit.c, fit.f
N = 16
SEEDS = range(106701001, 106701005)
RATES = np.array([[0.91, 0.72], [0.49, 0.31]])
DUE = np.array([1.0, 0.86, 0.73])
PATHS = (
    (1, 0),
    (2, 5),
    (8, 15),
    (16, 22),
    (20, 21),
    (13, 35),
    (22, 4),
    (3, 23),
    (31, 26),
    (27, 17),
    (34, 22),
    (14, 32),
)


def train(rng):
    rates = (1 + (rng.random((160, 2, 2)) < RATES).sum(0)) / 162

    def rate(v):
        return (1 + (rng.random(1920) < v).sum()) / 1922

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.09),
        1 - 2 * rate(0.115),
        rate(0.29),
        rate(0.21),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.07)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[modes, rng.integers(32, size=n)]
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.29)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.21).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.09), c.drawsign(rng, shape)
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
        c.drawsign(rng, shape, 0.09),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    g = sign * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.07)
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


W = margin.W
PAIRS = [(i, 5 - i, s, t) for i in range(3) for s, t in product((-1, 1), repeat=2)]


def laws():
    both = [(1 + s * W[i]) * (1 + t * W[j]) / 16 for i, j, s, t in PAIRS]
    return np.vstack(
        [a0.P @ ((a0.S[:, None, :] == f.S).all(-1)), np.full(16, 1 / 16), *both]
    )


DISTR = laws()
P = DISTR @ (f.S[:, None, :] == f.R).all(-1)


def links(rng):
    stack = np.array([np.repeat(f.S, (p * 32).astype(int), axis=0) for p in DISTR])
    weak = np.vstack([f.S, stack[5][::2]])
    return np.concatenate([stack, weak[None]])[:, :, rng.permutation(4)]


def coefficients(rho):
    return (DISTR @ W.T) * rho**env.m.ORDER


def signed(p, rho, obs):
    return (p @ coefficients(rho)) * W.T[f.index(obs)]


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


def evidence(net, k, event, obs):
    return b.e.likelihood(net, k, event, obs) @ P.T


def startlaw(rows):
    log = np.log(rows).sum(0)
    a = np.exp(log - log.max())
    return a / a.sum()


def prior(net, k, event, obs):
    return startlaw(evidence(net, k, event, obs))


def scan(state, p, like):
    start = 0.75 * state + 0.25 * (0.5 * p + 0.5 / len(p))
    out = np.vstack(
        [start, start * np.cumprod(like / like.max(-1, keepdims=True), axis=0)]
    )
    out /= out.sum(1, keepdims=True)
    return out[:-1], out[-1]


def bench(net, k, rho, w, dev, obs, event):
    a = signed(w, rho, obs)
    full = fit.t.tables(k, w @ P, obs)
    error = float(abs(16 * full - (1 + a @ W)).max())
    assert error < 1.0e-11
    q = b.e.posterior(net, event)[1]
    t = b.t.target(net, dev.task)
    post = d.norm(q * full[:, d.U])
    u = d0.util.contraction(post, dev.task, net, event, False)[0]
    j = b.t.choose(event, u)
    record = z.execute(dev, event, j)
    q2 = b.e.posterior(net, record)[1]
    label = c.take(b.decode(net, record, full), dev.task).round(12) >= 0
    rows = []
    for n in (0, 4, 8, 10):
        density, r = margin.parts(a, n)
        _, delta = margin.bounds(q, t, r)
        val = d0.util.contraction(q * density[:, d.U], dev.task, net, event, False)[0]
        guess, safe, ranks = margin.rank(val, event.i, delta)
        y = ((q2 * density[:, d.U])[:, None] @ t)[:, 0]
        e, _ = margin.bounds(q2, t, r)
        ok = abs(y) > e + margin.PAD
        assert np.array_equal(j[safe], guess[safe]) and np.array_equal(
            label[ok], y[ok] >= 0
        )
        skip = safe & ok.all(1)
        rows.append(
            [
                ranks.sum(),
                safe.sum(),
                ok.sum(),
                ok.all(1).sum(),
                skip.sum(),
                len(a) * n + (~skip).sum() * (11 - n),
            ]
        )
    return record, np.array(rows), error


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = train(rng)
    k = f.kernel(rho)
    wires = links(rng)
    rows = []
    errors = []
    for u, v in PATHS:
        old, g = history(rng, wires, u)
        state = p = prior(net, k, old, g)
        for mode in [u, v, np.where(np.arange(16) < 8, v, u), u]:
            dev, obs = draw(rng, 16, wires, mode)
            event = start(rng, dev)
            weights, _ = scan(state, p, evidence(net, k, event, obs))
            rec, row, err = bench(net, k, rho, weights, dev, obs, event)
            rows.append(row)
            errors.append(err)
            _, state = scan(state, p, evidence(net, k, rec, obs))
    return {"counts": sum(rows).tolist(), "error": max(errors)}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
