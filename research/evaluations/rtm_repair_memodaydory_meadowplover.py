"""Shared latent relation likelihood and leave-one-device-out reference checks."""

import json

import numpy as np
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
SEEDS = range(127701001, 127701005)
RATES = (0.025, 0.105, 0.185, 0.265)


def paths():
    return [(23 + i, 23 + (i + 4) % 12, 23 + (i + 9) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.49, 0.76, 0.96], len(event.i)))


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


def logz(p, x):
    u = np.log(x).sum(0)
    return u.max() + np.log(p @ np.exp(u - u.max()))


def shared(p, x):
    u = np.log(x)
    v = u.sum(0) - u
    return core.norm(p * np.exp(v - v.max(1, keepdims=True)))


def full(p, x):
    return core.norm(
        np.stack([p * np.delete(x, i, axis=0).prod(0) for i in range(len(x))])
    )


def gain(ctx, first, last, par):
    parts = np.asarray(ctx[:3])
    return logz(parts, likelihood(last, par)) - logz(parts, likelihood(first, par))


def advance(ctx, first, last, par, keep=False):
    return c.step(
        ctx,
        last,
        gain(ctx, first, last, par),
        par["eps"],
        np.inf if keep else par["reset"],
    )[0]


def tile(ctx):
    return np.asarray((t.UNIFORM, *ctx[:3]))


def prior(ctx, row, par, mode="memory", slot=None):
    _, y = c.read(ctx, par, row, mode, slot)
    x = (y.reshape(len(y), 8).mean(0) - par["center"]) / par["unit"]
    v = np.r_[0.0, np.r_[1.0, x] @ np.asarray(par["coef"])]
    w = np.exp(v - v.max())
    return (w / w.sum()) @ tile(ctx), y


def inspect(p, L, B, perm):
    n = len(L)
    q = shared(p, L)
    own = core.norm(q * L)
    post = p * L.prod(0)
    ref = post / post.sum()
    log = logz(p, B) - logz(p, L)
    base = L.copy()
    ratios = []
    for i in perm:
        current = p * base.prod(0)
        ratios.append(np.log((current @ (B[i] / L[i])) / current.sum()))
        base[i] = B[i]
    marginal = np.log((q * B).sum(1) / (q * L).sum(1)).sum()
    independent = np.log((B @ p) / (L @ p)).sum()
    changed = L.copy()
    changed[0] = 1.0
    err = [
        abs(q - full(p, L)).max(),
        abs(own - ref).max(),
        abs(sum(ratios) - log),
        abs(q[perm] - shared(p, L[perm])).max(),
        abs(q[0] - shared(p, changed)[0]).max(),
        abs(shared(p, L[:1])[0] - p).max(),
        abs(logz(p, L[:1]) - np.log(L[0] @ p)),
    ]
    return (
        err,
        np.array([log, marginal, independent]),
        [int(abs(log - marginal) > 1.0e-10), int(abs(log - independent) > 1.0e-10), n],
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    perm = np.random.default_rng(seed + 20000)
    sys, D = live.prepare(seed, rng)
    net, rho, k, wires = sys[3:]
    par = c.train(sys, D, np.random.default_rng(seed + 30000), rate)
    pre = core.setup(net)
    errors = np.zeros(7)
    vals = np.zeros(3)
    counts = np.zeros(5, int)
    for path in paths():
        old, notes, blocks = draw(rng, wires, path, rate, False)
        ctx = c.start(t.posterior(g.evidence(net, k, old, notes), par))
        for dev, obs, ev, x, _, _ in blocks:
            _, _, y, _, s, q = t.representation(sys[0], sys[1], x)
            p, _ = prior(ctx, y, par, slot=(s, q))
            first = g.evidence(net, k, ev, obs)
            L = likelihood(first, par)
            tab = live.predict(shared(p, L), rho, obs, par, True)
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
