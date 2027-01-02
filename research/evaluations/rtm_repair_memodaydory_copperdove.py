"""Condition each device on uncertain partial sharing before requesting any response."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowplover as base
import rtm_repair_memodaydory_tealsnipe as prev
import torch

c, core, g, z, live, m, t = (
    prev.c,
    prev.core,
    prev.g,
    prev.z,
    prev.live,
    prev.c.m,
    prev.layer3,
)
SEEDS = range(128901001, 128901005)
RATES = (0.035, 0.125, 0.205, 0.29)


def paths():
    return [(23 + i, 23 + (i + 5) % 12, 23 + (i + 8) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.43, 0.71, 0.93], len(event.i)))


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


def likelihood(x, par):
    return par["eps"] + 16 * (1 - par["eps"]) * x


A = np.array([0.0, 0.5, 1.0])


def pieces(p, x, a=A):
    v = a[:, None, None]
    return x[None] * v + (1 - v) * (x @ p)[None, :, None]


def joint(p, x, a=A):
    return (pieces(p, x, a).prod(1) @ p).mean()


def group(parts, x):
    v = A[None, :, None, None]
    m = v * x[None, None] + (1 - v) * (parts @ x.T)[:, None, :, None]
    return (np.prod(m, 2) * parts[:, None]).sum(2).mean(1)


def mixed(p, x, a=A):
    m = pieces(p, x, a)
    w = m.prod(1)[:, None, :] * p / m
    v = a[:, None, None]
    return core.norm((v * w + (1 - v) * p * w.sum(2, keepdims=True)).sum(0))


def slow(p, x, a=A):
    out = []
    for i in range(len(x)):
        u = pieces(p, np.delete(x, i, axis=0), a).prod(1) * p
        v = a[:, None]
        out.append((v * u + (1 - v) * p * u.sum(1, keepdims=True)).mean(0))
    return np.asarray(out)


def gain(ctx, first, end, par):
    p = np.array(ctx[:3])
    return np.log(group(p, likelihood(end, par)) / group(p, likelihood(first, par)))


def advance(ctx, first, last, par, keep=True):
    return c.step(
        ctx,
        last,
        gain(ctx, first, last, par),
        par["eps"],
        np.inf if keep else par["reset"],
    )[0]


def inspect(p, L, B, perm):
    q = mixed(p, L)
    r = slow(p, L)
    w = L.copy()
    total = np.log(joint(p, B) / joint(p, L))
    gains = []
    for i in perm:
        ref = mixed(p, w)[i]
        gains.append(np.log((ref @ B[i]) / (ref @ L[i])))
        w[i] = B[i]
    fix = L.copy()
    fix[0] = B[0]
    peak = np.eye(len(p))[p.argmax()]
    once = core.norm(q * L)
    err = [
        abs(q - core.norm(r)).max(),
        abs((r * L).sum(1) - joint(p, L)).max(),
        abs(sum(gains) - total),
        abs(q[perm] - mixed(p, L[perm])).max(),
        abs(q[0] - mixed(p, fix)[0]).max(),
        abs(mixed(p, L[:1])[0] - p).max(),
        abs(mixed(p, L, A[:1]) - p).max(),
        abs(mixed(p, L, A[-1:]) - base.shared(p, L)).max(),
        abs(mixed(peak, L) - peak).max(),
        abs(group(p[None], L)[0] - joint(p, L)),
        abs(joint(p, fix) / joint(p, L) - (q[0] @ B[0]) / (q[0] @ L[0])),
    ]
    change = (abs(core.norm(once * L) - once).max(1) > 1.0e-10).sum()
    return (
        err,
        np.array(
            [total, *[np.log(joint(p, B, a) / joint(p, L, a)) for a in A[:, None]]]
        ),
        [int(change), int((abs(q - p).max(1) > 1.0e-10).sum()), len(L)],
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    perm = np.random.default_rng(seed + 20000)
    sys, D = live.prepare(seed, rng)
    net, rho, k, wires = sys[3:]
    par = c.train(sys, D, np.random.default_rng(seed + 30000), rate)
    pre = core.setup(net)
    errors = np.zeros(11)
    vals = np.zeros(4)
    counts = np.zeros(5, int)
    for path in paths():
        old, notes, blocks = draw(rng, wires, path, rate, False)
        ctx = c.start(t.posterior(g.evidence(net, k, old, notes), par))
        for dev, obs, ev, x, _, _ in blocks:
            p = base.tile(ctx).mean(0)
            first = g.evidence(net, k, ev, obs)
            L = likelihood(first, par)
            tab = live.predict(mixed(p, L), rho, obs, par, True)
            bank = core.Channel(pre, core.prepare(pre, ev), tab)
            score = bank.score(dev.task, ev)
            rank = ranks(sr)
            choice = prev.world.best(prev.world.tied(ev, score), rank)
            ix = perm.permutation(len(choice))
            allowed = prev.world.tied(ev, score)
            assert np.array_equal(choice[ix], prev.world.best(allowed[ix], rank[ix]))
            rec = z.execute(dev, ev, choice)
            end = g.evidence(net, k, rec, obs)
            B = likelihood(end, par)
            err, v, n = inspect(p, L, B, ix)
            errors = np.maximum(errors, err)
            vals += v
            counts += [*n, int((rec.z == 0).sum()), 1]
            ctx = advance(ctx, first, end, par)
    assert max(errors) < 1.0e-10
    return {"error": errors.tolist(), "gain": vals.tolist(), "counts": counts.tolist()}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
