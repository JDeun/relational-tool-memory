"""Fit recurrent writes with the response of the selected action only."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_fernmagpie as memory
import rtm_repair_memodaydory_jaspergodwit as prob
import rtm_repair_memodaydory_sandswallow as pool
import torch

t = memory.t
b, z, l, a = t.b, t.z, t.l, t.a
h, d, c, f = b.h, b.d, b.c, b.f
N = 16
SEEDS = range(100301001, 100301005)
RATES = np.array([[0.83, 0.72], [0.36, 0.28]])
DUE = np.array([1.0, 0.89, 0.63])
PATHS = (
    (0, 1),
    (1, 2),
    (2, 0),
    (1, 0),
    (0, 2),
    (2, 1),
    (3, 4),
    (4, 5),
    (5, 3),
    (3, 6),
    (2, 7),
    (4, 0),
)


def train(rng):
    rates = (1 + (rng.random((160, 2, 2)) < RATES).sum(0)) / 162

    def rate(v):
        return (1 + (rng.random(1920) < v).sum()) / 1922

    m = d.model(
        np.broadcast_to(rates[:, None], (2, 3, 2)),
        1 - 2 * rate(0.215),
        1 - 2 * rate(0.165),
        rate(0.24),
        rate(0.17),
    )
    return m._replace(prior=h.unit(m.prior * (d.K != 2))), 1 - 2 * rate(0.145)


def draw(rng, n, wires, modes):
    shape = n, 4
    modes = np.broadcast_to(modes, (n,))
    r = wires[np.minimum(modes, 5)]
    r = np.where(modes[:, None] > 5, 1, r)
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.24)
    k = rng.integers(2, size=n)
    b = (rng.random(n) < 0.17).astype(int)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.215), c.drawsign(rng, shape)
    )
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.165),
        c.drawsign(rng, shape),
        rng.random(shape),
        RATES[b],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.215),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.065),
    )
    v = c.Device(
        sign, k, b, (a.prod(-1),), drive, rng.integers(3, size=shape), np.zeros(n), end
    )
    src = np.where(modes[:, None] == 6, np.roll(sign, 2, axis=1), sign)
    src *= np.where(modes[:, None] == 7, 1 - 2 * b[:, None], 1)
    g = np.where(
        r == 0,
        c.drawsign(rng, shape),
        src * r * (1 - 2 * k[:, None]) * c.drawsign(rng, shape, 0.145),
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


def links(rng):
    return np.array(
        [[1] * 4, [0] * 4, [-1] * 4, [1, 1, 0, -1], [0, -1, 1, -1], [-1, 0, 1, 0]]
    )[:, rng.permutation(4)]


def setup(seed, rng):
    base, head, dec = b.i.fit(seed, rng)
    net, rho = train(rng)
    return base, head, dec[0], net, rho, f.kernel(rho), links(rng)


def history(rng, wires, u):
    old, g = draw(rng, 48, wires, u)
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


def ring(v):
    return v * np.roll(v, -1, axis=-1)


RING = ring(f.R)
PRODUCT = ring(f.S)
GRID = list(product([1.0, 0.6, 1.4], [1.0, 0.0, 2.0], [0.0, -1.0, 1.0]))
TEMP = [round(0.35 + i * 0.05, 2) for i in range(27)]


def features(weights, rho):
    avg = weights @ f.R
    mean = rho * avg
    cov = rho**2 * (weights @ RING) - ring(mean)
    return np.stack([np.arctanh(mean), cov], -1), 1 - abs(avg).mean(-1, keepdims=True)


def write(feat, param):
    return feat * np.asarray(param[:2])


def read(x, bits):
    logits = (bits * x[:, :, 0]) @ f.S.T + (ring(bits) * x[:, :, 1]) @ PRODUCT.T
    return prob.unit(np.exp(logits - logits.max(1, keepdims=True)))


def analytic(feat, uncert, bits, param):
    vals = write(feat, param)
    vals[:, :, 0] *= 1 + 0.4 * param[2] * uncert
    return read(vals, bits)


def scaled(tab, exponent):
    return prob.unit(tab**exponent)


def extract(net, event, record):
    assert (
        np.all(event.z == c.CANCEL)
        and np.all(event.j == record.j)
        and np.all(record.z != c.CANCEL)
    )
    q = b.e.posterior(net, event)[1]
    lik = prob.select(b.t.possible(net, event), record.j, record.z)
    err = np.max(abs(d.norm(q * lik) - b.e.posterior(net, record)[1]))
    assert err < 1.0e-11
    return q, lik


def work(system, rng, pairs):
    _base, _head, _, net, rho, k, wires = system
    lst = []
    for u, v in pairs:
        old, sign = history(rng, wires, u)
        p = b.s.trust(net, k, old, sign)
        anchor = t.g.reset(p)
        state = p
        for mode in (u, v, np.where(np.arange(N) < rng.integers(1, 16), v, u)):
            dev, obs, event, x, cue, args, plain = batch(system, rng, mode)
            weights = pool.priors(
                "group", state, p, b.e.likelihood(net, k, event, obs), anchor
            )
            record = z.execute(dev, event, event.j)
            first, lik = extract(net, event, record)
            lst.append((weights, obs, cue, args, x, plain, first, lik))
            state = pool.settle(
                "group", state, b.e.likelihood(net, k, record, obs), anchor
            )
    weights, obs, cue, args, x, plain, first, lik = zip(*lst, strict=True)
    weights = np.vstack(weights)
    inp = tuple(torch.cat(values) for values in zip(*args, strict=True))
    bits = torch.cat(cue).numpy()
    feat, uncert = features(weights, rho)
    return {
        "tab": t.tables(k, weights, np.vstack(obs)),
        "adapter": t.tree(weights @ k[15].T, bits),
        "feat": feat,
        "u": uncert,
        "bits": bits,
        "args": inp,
        "x": torch.cat(x),
        "plain": torch.cat(plain),
        "post": np.vstack(first),
        "lik": np.vstack(lik),
    }


def loss(data, tab):
    r = d.norm(data["post"] * tab[:, d.U])
    return float(-np.log((r * data["lik"]).sum(1)).mean())


def grid(data):
    args = data["args"]
    state, n, _ = memory.prefix(args)
    rows = []
    for param in GRID:
        x = b.vec(write(data["feat"], param))
        T, ref = memory.inject(state, n, x)
        _, out, _, _ = memory.tail(args, T, n, ref, param[2])
        val = read(out.numpy(), data["bits"])
        direct = analytic(data["feat"], data["u"], data["bits"], param)
        rows.append([loss(data, m) for m in (val, direct)])

    def pick(values, candidates):
        return candidates[int(np.argmin(np.round(values, 13)))]

    internal, external = zip(*rows, strict=True)
    powers = {
        k: pick([loss(data, scaled(data[k], a)) for a in TEMP], TEMP)
        for k in ("tab", "adapter")
    }
    return dict(memory=pick(internal, GRID), simple=pick(external, GRID), **powers)


def calibrate(system, rng):
    pairs = [rng.choice(6, size=2, replace=False) for _ in range(12)]
    return grid(work(system, rng, pairs))


def assess(system, data, params):
    base, head = system[:2]
    args, feat, u, bits = (data[k] for k in ("args", "feat", "u", "bits"))
    p = params["memory"]
    x = b.vec(write(feat, p))
    val, y, _, _ = memory.circuit(args, x, p[2])
    _, direct, _, _ = memory.circuit(args, x, p[2], True)
    pred = a.replay(base, data["x"], val) @ head
    plain = data["plain"] @ head
    error = max(float(abs(pred - plain).max()), float(abs(y - direct).max()))
    assert error < 1.0e-10 and torch.equal(pred.sign(), plain.sign())
    tables = {
        "memory": read(y.numpy(), bits),
        "external": read(direct.numpy(), bits),
        "no_feedback": read(x.numpy(), bits),
        "fixed": read(feat, bits),
        "simple": analytic(feat, u, bits, params["simple"]),
        "raw": data["tab"],
        "calibrated": scaled(data["tab"], params["tab"]),
        "adapter": data["adapter"],
        "tree": scaled(data["adapter"], params["adapter"]),
        "remove": np.full_like(data["tab"], 1 / 16),
    }
    return {k: loss(data, table) for k, table in tables.items()}, error


def trial(seed):
    rng = np.random.default_rng(seed)
    system = setup(seed, rng)
    with torch.no_grad():
        params = calibrate(system, rng)
        test, error = assess(system, work(system, rng, PATHS), params)
    return {"params": params, "test": test, "error": error}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
