"""Audit the conditional Bayes factor at the action actually taken."""

import json

import numpy as np
import rtm_repair_memodaydory_sedgequail as e
import torch

core, gate, model = e.model.core, e.gate, e.model
data, g, law, live, b, z, layer = e.data, e.g, e.law, e.live, e.b, e.z, e.layer
SEEDS = range(123101001, 123101005)
RATES = (0.04, 0.12, 0.21, 0.32)


def paths(reverse=True):
    if not reverse:
        raise ValueError("test only on held out pairs")
    return [(23 + i, 23 + (i + 4) % 12, 23 + (i + 11) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.45, 0.72, 0.95], len(event.i)))


def samples(system, D, rng, rate, reverse=True, details=False):
    base, _, _, net, _rho, k, wires = system
    data = []
    for old, _, batches in law.trainset(net, k, wires, rng, reverse, rate):
        rows = []
        for dev, obs, _, record, _ in batches:
            ev = pressure(record._replace(z=np.full_like(record.z, g.c.CANCEL)), rng)
            new = z.execute(dev, ev, ev.j)
            rows.append((dev, obs, ev, g.evidence(net, k, new, obs)))
        data.append((old, np.vstack([r[-1] for r in rows]), rows))
    par = law.fit(data, False)
    obs = np.vstack([r[1] for _, _, seq in data for r in seq])
    x, _ = g.l.extended(rng, obs, 8)
    f = e.data.features(base, system[1], x)
    par["maps"] = e.data.fit(f, obs)
    return (par, data, f) if details else par


def train(system, D, rng, rate, details=False, reverse=True):
    par, seq, f = samples(system, D, rng, rate, reverse, True)
    net, k = system[3], system[5]
    rows = []
    for old, _, batches in seq:
        state = law.start(old, par)
        for _, obs, event, like in batches:
            p, h, _, r = law.advance(state, g.evidence(net, k, event, obs), par)
            rows.append((p, h, r, gate.ratio(p, like, par)))
            state = law.advance(state, like, par)[2]
    p, h, a, d = map(np.concatenate, zip(*rows))
    y = f[2]
    scale = np.maximum(y.std(0), 1.0e-6)
    x = gate.design(p, a, (y - y.mean(0)) / scale)
    par.update(
        offset=y.mean(0).tolist(),
        scale=scale.tolist(),
        joint=gate.regress(x, h, a, d),
        short=gate.regress(x[:, :3], h, a, d),
    )
    return (par, seq) if details else par


def draw(rng, wires, path, rate, shared):
    u, v, t = path
    past, notes = layer.history(rng, wires, u, rate)
    blocks = []
    for m in (u, v, t, u):
        dev, obs = layer.data.draw(rng, wires, m, rate)
        event = pressure(g.start(rng, dev), rng)
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future))
    return past, notes, blocks


def blend(tab, c):
    return (1 - c[:, None]) / 16 + tab * c[:, None]


def weight(c, b):
    return c * b / (1 - c + c * b)


def forecast(pre, view, tab, event, j):
    m, q = view
    h = core.norm(m * tab)
    u = core.norm(m)
    probs = []
    for v in (-1, 0, 1):
        term = (
            q * core.likelihood(pre, j, np.full_like(j, v), event.due[:, None, None])
        ).sum(1)
        probs.append(np.stack([(term * x).sum(1) for x in (u, h)], 1))
    return np.stack(probs, -1)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    net, rho, k, wires = system[3:]
    par = train(system, D, rng, rate)
    pre = core.setup(net)
    counts = np.zeros(4, int)
    errors = np.zeros(5)
    for path in paths():
        past, notes, blocks = draw(rng, wires, path, rate, False)
        ctx = law.start(g.evidence(net, k, past, notes), par)
        for dev, obs, ev, _, _, _ in blocks:
            p, h, _, a = law.advance(ctx, g.evidence(net, k, ev, obs), par)
            tab = live.predict(p, rho, obs, par, True)
            view = core.prepare(pre, ev)
            probs = forecast(pre, view, tab, ev, ev.j)
            u, r = probs.transpose(1, 0, 2)
            rec = z.execute(dev, ev, ev.j)
            like = g.evidence(net, k, rec, obs)
            d = gate.ratio(p, like, par)
            ctx = law.advance(ctx, like, par)[2]
            ix = np.arange(len(p)), rec.z.astype(int) + 1
            mass = view[0] * (
                view[1] * core.likelihood(pre, rec.j, rec.z, rec.due[:, None, None])
            ).sum(1)
            assert np.allclose(
                16 * (core.norm(mass) * tab).sum(1), d, atol=1.0e-12, rtol=0
            )

            def post(c, mass=mass, tab=tab):
                return core.norm(mass * blend(tab, c))

            w = weight(h, d)
            target = post(h)
            ref = (1 - w[:, None]) * core.norm(mass) + w[:, None] * core.norm(
                mass * tab
            )
            err = np.abs(post(w) - target).max(1)
            counts += [
                len(d),
                int((rec.z == 0).sum()),
                int((err > 1.0e-10).sum()),
                int((u[ix] > r[ix]).sum()),
            ]
            errors = np.maximum(
                errors,
                [
                    abs(probs.sum(-1) - 1).max(),
                    abs(d / a - r[ix] / u[ix]).max(),
                    abs((u * (r / u)).sum(1) - 1).max(),
                    abs(target - ref).max(),
                    err.max(),
                ],
            )
    assert max(errors[:4]) < 1.0e-10, errors
    return {"counts": counts.tolist(), "error": errors.tolist()}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
