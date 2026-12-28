"""Condition each device on uncertain partial sharing before requesting any response."""

import json

import numpy as np
import rtm_repair_memodaydory_copperdove as ref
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
SEEDS = range(130301001, 130301005)
RATES = (0.03, 0.14, 0.22, 0.30)


def paths():
    return [(23 + i, 23 + (i + 3) % 12, 23 + (i + 10) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.51, 0.73, 0.91], len(event.i)))


def draw(rng, wires, path, rate, shared, rand=None):
    u, v, t = path
    past, notes = m.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, t, u):
        if rand is not None:
            mode = rand.integers(23, 35, 16)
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


def omit(u):
    if np.all(u > 0):
        return u.prod(0) / u
    a = np.ones_like(u)
    a[1:] = u[:-1].cumprod(0)
    a[:-1] *= u[:0:-1].cumprod(0)[::-1]
    return a


def normalized(p, x):
    mu = x @ p
    if np.any(mu <= 0):
        raise ValueError("unsupported observation")
    u = x / mu[:, None]
    return u, (1 + u) * 0.5, mu


def mixed(p, x):
    u, v, _ = normalized(p, x)
    a, b = omit(u), omit(v)
    return core.norm(p * (1 + a + 0.5 * (b + (b @ p)[:, None])))


def logz(p, x):
    u, v, mu = normalized(p, x)
    return np.log(mu).sum() + np.log1p((u.prod(0) + v.prod(0)) @ p) - np.log(3.0)


def joint(p, x):
    return np.exp(logz(p, x))


def grouped(parts, x):
    mu = parts @ x.T
    if np.any(mu <= 0):
        raise ValueError("unsupported observation")
    u = x[None] / mu[:, :, None]
    v = (1 + u) * 0.5
    return (
        np.log(mu).sum(1)
        + np.log1p(((u.prod(1) + v.prod(1)) * parts).sum(1))
        - np.log(3.0)
    )


def gain(ctx, first, end, par):
    equal = np.array_equal(ctx[1], ctx[2])
    p = np.stack(ctx[: 2 if equal else 3])
    delta = grouped(p, likelihood(end, par)) - grouped(p, likelihood(first, par))
    return np.r_[delta, delta[-1]] if equal else delta


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    sr = np.random.default_rng(seed + 10000)
    rand = np.random.default_rng(seed + 20000)
    sys, D = live.prepare(seed, rng)
    net, rho, k, wires = sys[3:]
    par = c.train(sys, D, np.random.default_rng(seed + 30000), rate)
    pre = core.setup(net)
    rows = []
    for split in (False, True):
        errs = np.zeros(10)
        counts = np.zeros(6, int)
        for path in paths():
            old, notes, blocks = draw(
                rng, wires, path, rate, False, rand if split else None
            )
            ctx = c.start(t.posterior(g.evidence(net, k, old, notes), par))
            for dev, obs, ev, _, _, _ in blocks:
                p = base.tile(ctx).mean(0)
                first = g.evidence(net, k, ev, obs)
                L = likelihood(first, par)
                q = mixed(p, L)
                candidates = [q, ref.mixed(p, L), core.norm(ref.slow(p, L))]
                banks = [
                    core.Channel(
                        pre, core.prepare(pre, ev), live.predict(w, rho, obs, par, True)
                    )
                    for w in candidates
                ]
                rank = ranks(sr)
                act = [
                    prev.world.best(prev.world.tied(ev, b.score(dev.task, ev)), rank)
                    for b in banks
                ]
                rec = z.execute(dev, ev, act[0])
                ans = [b.update(rec) for b in banks]
                end = g.evidence(net, k, rec, obs)
                B = likelihood(end, par)
                perm = rand.permutation(16)
                point = np.eye(35)[p.argmax()]
                altered = L.copy()
                altered[0] = B[0]
                inc = gain(ctx, first, end, par)
                er = [
                    abs(q - candidates[1]).max(),
                    abs(q - candidates[2]).max(),
                    abs(q[perm] - mixed(p, L[perm])).max(),
                    abs(q[0] - mixed(p, altered)[0]).max(),
                    abs(mixed(p, L[:1])[0] - p).max(),
                    abs(mixed(point, L) - point).max(),
                    abs(
                        logz(p, B)
                        - logz(p, L)
                        - np.log(ref.joint(p, B) / ref.joint(p, L))
                    ),
                    abs(inc - ref.gain(ctx, first, end, par)).max(),
                    abs(gain(ctx, first, first, par)).max(),
                    abs(np.stack(ans) - ans[0]).max(),
                ]
                errs = np.maximum(errs, er)
                counts += [
                    1,
                    len(q),
                    int(np.array_equal(ctx[1], ctx[2])),
                    int((np.stack(act) != act[0]).sum()),
                    int(
                        (
                            (np.stack(ans).round(12) >= 0) != (ans[0].round(12) >= 0)
                        ).sum()
                    ),
                    int((rec.z == 0).sum()),
                ]
                ctx = c.step(ctx, end, inc, par["eps"], np.inf)[0]
        assert max(errs) < 1.0e-10 and not counts[3:5].any()
        rows.append({"counts": counts.tolist(), "errors": errs.tolist()})
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
