"""Measure three-way response information inside the best-action set."""

import json

import numpy as np
import rtm_repair_memodaydory_mossywren as m
import torch

core, live, cell, world, g, t, z = m.core, m.live, m.cell, m.world, m.g, m.layer3, m.z
SEEDS = range(126101001, 126101005)
RATES = (0.045, 0.135, 0.215, 0.295)


def paths():
    return [(23 + i, 23 + (i + 7) % 12, 23 + (i + 10) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.46, 0.74, 0.93], len(event.i)))


def draw(rng, wires, path, rate, shared):
    u, v, t = path
    past, notes = m.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, t, u):
        dev, obs = m.layer.data.draw(rng, wires, mode, rate)
        event = pressure(g.start(rng, dev), rng)
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = m.b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future))
    return past, notes, blocks


def ranks(rng, n=16):
    return rng.random((n, 8)).argsort(1)


def legs(ctx, rho, obs, par):
    return np.stack(
        [live.predict(p[None], rho, obs, par, True) for p in (t.UNIFORM, *ctx[:2])], 1
    )


def forecast(pre, view, tabs, due):
    mass, q = view
    p = tabs * mass[:, None]
    p = p / p.sum(-1, keepdims=True)
    _, r, _, _, scale = pre
    out = []
    for o in range(2):
        h = (q * r[:, o, None]).sum(1)
        a = (p * h[:, None]).sum(-1, keepdims=True) * due[:, None, None]
        delta = q[:, o] * r[o, o] - q[:, o + 2] * r[o + 2, o]
        b = ((-1) ** o * scale * due[:, None, None]) * ((p * delta[:, None]) @ core.S)
        out.append(
            np.stack(
                ((a - b) * 0.5, np.broadcast_to(1 - a, b.shape), (a + b) * 0.5), -1
            )
        )
    return np.stack(out, 3).reshape(len(due), len(tabs[0]), 8, 3)


def expand(net, event, tabs):
    raw = cell.posterior(net, event)
    idx = g.b.e.FLIP
    w = net.rate[idx]
    s = net.probe[idx]
    post = np.stack([cell.direct(raw, tab) for tab in tabs.transpose(1, 0, 2)], 1)
    a = event.due[:, None, None]
    return np.stack(
        (
            a * (post @ (w * (1 - s) * 0.5)),
            1 - a * (post @ w),
            a * (post @ (w * (1 + s) * 0.5)),
        ),
        -1,
    )


def entropy(p):
    return -(p * np.log(np.where(p > 0, p, 1.0))).sum(-1)


def js(p):
    return entropy(p.mean(1)) - entropy(p).mean(1)


def kl(p):
    center = p.mean(1, keepdims=True)
    return (
        (p * np.log(np.where(p > 0, p, 1) / np.where(center > 0, center, 1)))
        .sum(-1)
        .mean(1)
    )


def tied(event, score):
    v = np.where(np.arange(8) // 2 != event.i[:, None] // 2, score.round(12), -np.inf)
    return v == v.max(1, keepdims=True)


def best(mask, priority):
    return np.where(mask, priority, 9).argmin(1)


def choose(mask, priority, info):
    peak = np.where(mask, info, -np.inf).max(1, keepdims=True)
    sub = mask & (info >= peak - 1.0e-12)
    return best(sub, priority), sub


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    coord = np.random.default_rng(seed + 20000)
    sys, D = live.prepare(seed, rng)
    net, rho, k, wires = sys[3:]
    pre = core.setup(net)
    par = t.train(sys, D, np.random.default_rng(seed + 30000), rate)
    out = []
    for path in paths():
        counts = np.zeros(8, int)
        err = np.zeros(7)
        sums = np.zeros(3)
        past, notes, blocks = draw(rng, wires, path, rate, False)
        state = t.init(g.evidence(net, k, past, notes), par)
        for dev, obs, ev, _, _, _ in blocks:
            rank = ranks(sr)
            view = core.prepare(pre, ev)
            tab = t.plan(state, par, rho, obs, "external")[0]
            values = core.Channel(pre, view, tab).score(dev.task, ev)
            tabs = legs(state, rho, obs, par)
            p = forecast(pre, view, tabs, ev.due)
            rr = expand(net, ev, tabs)
            assert min(p.min(), rr.min()) >= -1.0e-12
            info = js(p)
            assert info.min() >= -1.0e-12 and info.max() <= np.log(3) + 1.0e-12
            mask = tied(ev, values)
            j, sub = choose(mask, rank, info)
            ref = best(mask, rank)
            j96 = choose(mask, rank, kl(rr))[0]
            order = coord.permutation(4)
            ev2 = world.move(ev, order)
            cols = world.request(np.arange(8), order)
            groups = g.f.index(g.f.S[:, order])
            raw = np.argsort(groups)
            v = core.prepare(pre, ev2)
            val = core.Channel(pre, v, tab[:, raw]).score(dev.task[:, order], ev2)
            p2 = forecast(pre, v, tabs[:, :, raw], ev2.due)
            mask2 = tied(ev2, val)
            j2 = cols[choose(mask2, rank[:, cols], js(p2))[0]]
            boundary = (mask[:, cols] != mask2).any(1)
            assert not np.any((j2 != j) & ~boundary)
            err = np.maximum(
                err,
                [
                    abs(p - rr).max(),
                    abs(p.sum(-1) - 1).max(),
                    abs(info - kl(rr)).max(),
                    abs(p[:, :, cols] - p2).max(),
                    abs(val - values[:, cols]).max(),
                    abs(info[:, cols] - js(p2)).max(),
                    abs(info - js(p[..., ::-1])).max(),
                ],
            )
            ix = np.arange(len(j))
            counts += [
                len(j),
                sum(mask.sum(1) > 1),
                sum((mask != sub).any(1)),
                sum(sub.sum(1) > 1),
                sum(j != ref),
                sum(j != j96),
                sum(boundary),
                sum(j != j2),
            ]
            sums += [info[ix, ref].sum(), info[ix, j].sum(), info[ix, j].max()]
            rec = z.execute(dev, ev, j)
            state = t.finish(
                state, g.evidence(net, k, ev, obs), g.evidence(net, k, rec, obs), par
            )
        assert max(err) < 1.0e-10
        out.append(
            {"count": counts.tolist(), "error": err.tolist(), "info": sums.tolist()}
        )
    return out


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    with torch.no_grad():
        return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
