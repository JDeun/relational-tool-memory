"""Binary sharing with the same two-device law and no half-shared product."""

import json

import numpy as np
import rtm_repair_memodaydory_sorrelheron as ternary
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
SEEDS = range(132301001, 132301005)
RATES = (0.02, 0.115, 0.215, 0.295)


def paths():
    return [(23 + i, 23 + (i + 2) % 12, 23 + (i + 7) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.49, 0.71, 0.98], len(event.i)))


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


def norm(x):
    s = x.sum(-1, keepdims=True)
    if np.any(s <= 0):
        raise ValueError("unsupported evidence")
    return x / s


def pack(parts):
    return np.stack(parts[1 : 3 if parts[2] is parts[3] else 4])


def unpack(p, z, a):
    out = np.empty(4)
    out[0] = a[22]
    out[1 : len(p) + 1] = z
    if len(p) == 2:
        out[3] = z[-1]
    return out


def source(parts, w, x, with_proof=False):
    p = pack(parts)
    weight = w[1:].copy()
    if len(p) == 2:
        weight[1] += weight[2]
    weight = weight[: len(p)]
    mu = x @ p.T
    a = x.prod(0)
    m0 = mu.prod(0)
    ax = a / x if np.all(x > 0) else omit(x)
    mx = m0 / mu if np.all(mu > 0) else omit(mu)
    y = 7 * ((mx * weight) @ p)
    y += ax * (5 * (weight @ p))
    y[:, 22] += 12 * w[0] * ax[:, 22]
    r = norm(y)
    if with_proof:
        return r, unpack(p, (7 * m0 + 5 * (p @ a)) / 12, a)
    return r


def evidence(parts, x):
    p = pack(parts)
    a = x.prod(0)
    return unpack(p, (7 * (x @ p.T).prod(0) + 5 * (p @ a)) / 12, a)


def literal(p, w, x):
    y = np.zeros_like(x, dtype=float)
    z = np.zeros(len(w))
    for rate, prob in ((0.0, 7 / 12), (1.0, 5 / 12)):
        joint = (1 - rate) * (x @ p.T)[:, :, None] + rate * x[:, None]
        z += prob * (joint.prod(0) * p).sum(1)
        for i in range(len(x)):
            a = joint[:i].prod(0) * joint[i + 1 :].prod(0) * p
            y[i] += prob * (w @ (rate * a + (1 - rate) * a.sum(1, keepdims=True) * p))
    return norm(y), z, y.sum(1)


def logomit(x):
    with np.errstate(divide="ignore"):
        v = np.log(x)
    a = np.zeros_like(v)
    a[1:] = v[:-1].cumsum(0)
    a[:-1] += v[:0:-1].cumsum(0)[::-1]
    return a


def stable(p, w, x):
    mu = x @ p.T
    with np.errstate(divide="ignore"):
        lm = logomit(mu)
        la = logomit(x)
        r = np.full(x.shape, -np.inf)
        for k in range(len(w)):
            branch = np.logaddexp(np.log(7) + lm[:, k, None], np.log(5) + la)
            r = np.logaddexp(r, np.log(w[k]) + np.log(p[k]) + branch)
        scale = r.max(1, keepdims=True)
        if not np.isfinite(scale).all():
            raise ValueError("zero leave-one-out evidence")
        direct = np.logaddexp.reduce(np.log(x).sum(0) + np.log(p), axis=1)
        return norm(np.exp(r - scale)), np.logaddexp(
            np.log(7) + np.log(mu).sum(0), np.log(5) + direct
        ) - np.log(12)


def slots(ctx):
    return (t.UNIFORM, *ctx[:3])


def commit(ctx, end, eps, trace, share=True):
    rec = t.law.base.initial(end, eps)
    if share and ctx[2] is c.EMPTY:
        rec.setflags(write=False)
        short = rec
    else:
        q = rec * ctx[2]
        short = q / q.sum()
    return ctx[0], rec, short, trace, 0.0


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
        errs = np.zeros(14)
        counts = np.zeros(10, int)
        for path in paths():
            old, notes, blocks = draw(
                rng, wires, path, rate, False, rand if split else None
            )
            ctx = c.start(t.posterior(g.evidence(net, k, old, notes), par))
            alt = ctx
            w = wa = np.ones(4) / 4
            for dev, obs, ev, _, _, _ in blocks:
                first = g.evidence(net, k, ev, obs)
                L = likelihood(first, par)
                parts = slots(ctx)
                p = np.stack(parts)
                q, proof = source(parts, w, L, True)
                u, dl, minus = literal(p, w, L)
                v, logs = stable(p, w, L)
                other = source(slots(alt), wa, L)
                old = ternary.source(parts, w, L)
                candidates = [q, u, v, other, old]
                banks = [
                    core.Channel(
                        pre, core.prepare(pre, ev), live.predict(h, rho, obs, par, True)
                    )
                    for h in candidates
                ]
                rank = ranks(sr)
                act = np.stack(
                    [
                        prev.world.best(
                            prev.world.tied(ev, b.score(dev.task, ev)), rank
                        )
                        for b in banks
                    ]
                )
                rec = z.execute(dev, ev, act[0])
                ans = np.stack([b.update(rec) for b in banks])
                sig = ans.round(12) >= 0
                end = g.evidence(net, k, rec, obs)
                B = likelihood(end, par)
                perm = rand.permutation(16)
                replace = L.copy()
                replace[0] = B[0]
                zl = evidence(parts, L)
                zb = evidence(parts, B)
                post = norm(w * zb)
                check = norm(norm(w * zl) * (zb / zl))
                err = [
                    abs(q - u).max(),
                    abs(q - v).max(),
                    abs(q - other).max(),
                    abs(q[0] - source(parts, w, replace)[0]).max(),
                    abs(q[perm] - source(parts, w, L[perm])).max(),
                    abs(np.log(zl) - logs).max(),
                    abs(np.log(zl) - np.log(dl)).max(),
                    abs(np.log((q * L).sum(1) * minus) - np.log(w @ zl)).max(),
                    abs(post - check).max(),
                    abs(np.log(zb) - stable(p, w, B)[1]).max(),
                    abs(ans[:4] - ans[0]).max(),
                    abs(ctx[2] - alt[2]).max(),
                    abs(proof - zl).max(),
                    abs(
                        literal(p, w, L[:2])[0] - ternary.literal(p, w, L[:2])[0]
                    ).max(),
                ]
                errs = np.maximum(errs, err)
                counts += [
                    1,
                    len(q),
                    int(ctx[1] is ctx[2]),
                    int(np.array_equal(alt[1], alt[2])),
                    int((act[1:4] != act[0]).sum()),
                    int((sig[1:4] != sig[0]).sum()),
                    int((act[-1] != act[0]).sum()),
                    int((sig[-1] != sig[0]).sum()),
                    int((rec.z == 0).sum()),
                    int((abs(q - old) > 1e-10).any(1).sum()),
                ]
                w = 0.75 * post + 0.25 / 4
                wa = 0.75 * norm(wa * evidence(slots(alt), B)) + 0.25 / 4
                ctx = commit(ctx, end, par["eps"], ctx[3])
                alt = commit(alt, end, par["eps"], alt[3], False)
        assert max(errs) < 1.0e-10 and not counts[4:6].any()
        rows.append({"counts": counts.tolist(), "errors": errs.tolist()})
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
