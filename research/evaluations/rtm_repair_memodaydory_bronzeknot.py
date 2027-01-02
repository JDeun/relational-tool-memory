"""Transport cues and candidate axes without changing physical observations."""

import json
from itertools import permutations

import numpy as np
import rtm_repair_memodaydory_prairiepipit as prior
import torch

core, gate, model, e = prior.core, prior.gate, prior.model, prior.e
data, g, law, live, b, z, layer = e.data, e.g, e.law, e.live, e.b, e.z, e.layer
forecast, blend = prior.forecast, prior.blend
SEEDS = range(124501001, 124501005)
RATES = (0.03, 0.11, 0.19, 0.28)


def paths(reverse=True):
    if not reverse:
        raise ValueError("test only on held out pairs")
    return [(23 + i, 23 + (i + 5) % 12, 23 + (i + 9) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.52, 0.81, 0.97], len(event.i)))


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


def transport(order, flip):
    table = g.ref.DISTR
    index = g.f.index(g.f.S[:, order] * flip)
    rows = table[:, index]
    lookup = {tuple(row): i for i, row in enumerate(rows)}
    sigma = np.array([lookup[tuple(row)] for row in table])
    assert np.array_equal(rows[sigma], table)
    assert np.array_equal(g.before.FAMILY[sigma], g.before.FAMILY)
    return sigma


def request(j, perm):
    return perm[j // 2] * 2 + j % 2


def move(ev, order):
    inv = np.argsort(order)
    return ev._replace(
        hist=(ev.hist[0][:, order],), i=request(ev.i, inv), j=request(ev.j, inv)
    )


def winners(ev, scores):
    allowed = np.arange(8) // 2 != ev.i[:, None] // 2
    best = np.where(allowed, scores, -np.inf).max(1, keepdims=True)
    return allowed & (best - scores <= 1.0e-10)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sys, D = live.prepare(seed, rng)
    net, rho, k, wires = sys[3:]
    par = train(sys, D, rng, rate)
    pre = core.setup(net)
    counts = np.zeros(5, int)
    errors = np.zeros(5)
    for path in paths():
        order = rng.permutation(4)
        inv = np.argsort(order)
        flip = g.f.S[rng.integers(16)]
        sigma = transport(order, flip)
        past, notes, blocks = draw(rng, wires, path, rate, False)
        ctx = law.start(g.evidence(net, k, past, notes), par)
        alt = law.start(
            g.evidence(net, k, move(past, order), notes[:, order] * flip), par
        )
        for dev, obs, ev, _, _, _ in blocks:
            ev2 = move(ev, order)
            cue = obs[:, order] * flip

            def read(state, event, bits, job, net=net, k=k, rho=rho, par=par, pre=pre):
                p, h, _, _ = law.advance(state, g.evidence(net, k, event, bits), par)
                tab = live.predict(law.mix(p, h), rho, bits, par, True)
                mem = core.Channel(pre, core.prepare(pre, event), tab)
                return mem, mem.score(job, event), p, h

            m, v, p, h = read(ctx, ev, obs, dev.task)
            n, t, u, q = read(alt, ev2, cue, dev.task[:, order])
            score = t.reshape(-1, 4, 2)[:, inv].reshape(-1, 8)
            j = b.t.choose(ev, v)
            other = request(b.t.choose(ev2, t), order)
            win = winners(ev, v)
            assert np.array_equal(win, winners(ev, score))
            assert np.all(win[np.arange(len(j)), other])
            canonical = win.argmax(1)
            rec = z.execute(dev, ev, canonical)
            rec2 = move(rec, order)
            value = m.update(rec)
            second = n.update(rec2).reshape(-1, 4, 3)[:, inv].reshape(-1, 12)
            ctx = law.advance(ctx, g.evidence(net, k, rec, obs), par)[2]
            alt = law.advance(alt, g.evidence(net, k, rec2, cue), par)[2]
            errors = np.maximum(
                errors,
                [
                    abs(p - u[:, sigma]).max(),
                    abs(h - q).max(),
                    abs(v - score).max(),
                    abs(value - second).max(),
                    abs(ctx[0] - alt[0][np.ix_(sigma, sigma)]).max(),
                ],
            )
            counts += [
                len(j),
                int((win.sum(1) > 1).sum()),
                int((j != other).sum()),
                int((j != b.t.choose(ev, score)).sum()),
                int(((value.round(11) >= 0) != (second.round(11) >= 0)).sum()),
            ]
    assert max(errors) < 1.0e-10, errors
    return {"counts": counts.tolist(), "error": errors.tolist()}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    checks = sum(
        len(transport(list(order), s))
        for order in permutations(range(4))
        for s in g.f.S
    )
    return {
        "checks": checks,
        "rows": [trial(s, r) for s, r in zip(seeds, RATES, strict=True)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
