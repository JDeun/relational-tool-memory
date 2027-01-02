"""Move a conditional contraction mask upstream of a recurrent delta write."""

import json

import numpy as np
import rtm_repair_memodaydory_alpineheron as model
import rtm_repair_memodaydory_paleauk as layer
import torch

g, key, b, z, w = layer.g, layer.key, layer.b, layer.z, layer.w
SEEDS = range(114701001, 114701005)
BITS = 1 << np.arange(8)


def pack(mask):
    return mask.reshape(-1, 8).astype(int) @ BITS


def unpack(code):
    return ((code[:, None] & BITS) != 0).reshape(-1, 2, 4)


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def frame(q, k, beta):
    p = q - k * (beta * dot(k, q))
    cross = torch.linalg.cross
    norm = torch.nn.functional.normalize
    axis = torch.where(p.norm(dim=-1, keepdim=True) > 1.0e-13, p, k)
    axis = torch.where(
        axis.norm(dim=-1, keepdim=True) > 1.0e-13, axis, q.new_tensor([1.0, 0.0, 0.0])
    )
    e = norm(axis, dim=-1, eps=1.0e-30)
    u = cross(e, k)
    fallback = torch.eye(3, dtype=q.dtype)[e.abs().argmin(-1)]
    n = norm(
        torch.where(u.norm(dim=-1, keepdim=True) > 1.0e-12, u, cross(e, fallback)),
        dim=-1,
    )
    d = n + cross(e, n)
    return n, d, d - k * (beta * dot(k, d))


def vectors(args):
    q, k, _, _, beta = args
    return q[:, 7, 0], k[:, 7, 2, 0], beta[:, 7, 2, 0, None]


def read(live, n):
    return (255 * dot(live[:, 0, :, 0], n).squeeze(-1).numpy()).round().astype(int)


def undo(live, args, saved):
    n, _, jump = frame(*vectors(args))
    live[:, 0, :, 0] -= jump * (dot(live[:, 0, :, 0], n) - saved)


def circuit(args, code):
    s, _, reads = key.m.f.prefix(args)
    q, k, v, _, beta = args
    for j in range(3):
        a = k[:, 7, j]
        if j == 2:
            n, d, _ = frame(*vectors(args))
            saved = dot(s[:, 0, :, 0], n)
            s[:, 0, :, 0] += d * (b.vec(code / 255)[:, None] - saved)
        error = v[:, 7, j] - w.project(s, a)
        s = s + w.outer(a, beta[:, 7, j, :, None] * error)
    last = torch.where((k != 0).any(dim=(1, 2, 4))[..., None], w.read(s, q[:, 7]), 0.0)
    return torch.stack([*reads, last], 1), s, saved, read(s, n)


def plan(post, task, net, event):
    t = b.t.target(net, task)
    rate = net.rate[b.e.FLIP].T[:2][None] * event.due[:, None, None]
    mu = net.probe[b.e.FLIP].T
    T = (post[:, None] @ t)[:, 0]
    weight = post[:, None] * rate
    A = weight @ t
    H = (weight * np.abs(mu.reshape(4, 2, -1)).max(0)) @ abs(t)
    return pack(abs(A) < H + 1.0e-12), (
        weight,
        t,
        mu,
        abs(A),
        abs(T[:, None] - A).sum(-1),
    )


def finish(code, ctx):
    weight, t, mu, lower, timeout = ctx
    n = len(code)
    rows, op, col = np.where(unpack(code))
    value = np.broadcast_to(lower[:, :, :, None], (n, 2, 4, 4)).copy()
    if len(rows):
        projection = weight[rows, op] * t.transpose(0, 2, 1)[rows, col]
        v = mu[op[:, None] + 2 * np.arange(4)] @ projection[:, :, None]
        value[rows, op, col] = np.maximum(lower[rows, op, col, None], abs(v[:, :, 0]))
    total = timeout[:, :, None] + value.sum(2)
    return 0.935 * (0.5 + total.transpose(0, 2, 1).reshape(n, 8) / 8)


def posterior(net, event, tab):
    return g.d.norm(b.e.posterior(net, event)[1] * tab[:, g.d.U])


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    params = model.train(system, rng, rate)
    pair, eps = params["pair"], params["eps"]
    counts = np.zeros(9, dtype=int)
    errors = []
    for u, v, a in model.PATHS:
        old, notes = layer.history(rng, wires, u, rate)
        state = g.reset(layer.start(net, k, old, notes, params), 35)
        for mode in (u, v, a, u):
            dev, obs, event, x, cue, args, plain = layer.batch(system, rng, mode, rate)
            p = model.scan(state, g.evidence(net, k, event, obs), pair, eps)[0]
            tab = key.full(g.signed(p, rho, cue.numpy()) * (1 - eps)) / 16
            post = posterior(net, event, tab)
            code, ctx = plan(post, dev.task, net, event)
            null = plan(b.e.posterior(net, event)[1], dev.task, net, event)[0]
            y, live, saved, got = circuit(args, code)
            assert np.array_equal(
                code, got
            ) and saved.untyped_storage().nbytes() == 8 * len(code)
            pred = g.fit.a.replay(base, x, y) @ head
            errors.append(float(abs(pred - plain @ head).max()))
            assert torch.equal(pred.sign(), (plain @ head).sign())
            direct = g.d0.util.contraction(post, dev.task, net, event, False)[0]
            values = finish(got, ctx)
            j = b.t.choose(event, values)
            assert np.array_equal(j, b.t.choose(event, finish(code, ctx)))
            errors.append(float(abs(values - direct).max()))
            q, k0, r = vectors(args)
            _n, d, _ = frame(q, k0, r)
            delta = dot(k0, d) * (b.vec(got / 255)[:, None] - saved)
            clean = key.unroll(key.m.f.prefix(args)[0], args, 7)
            follow = layer.batch(system, rng, u, rate)[5]
            target = layer.old.follow(clean, follow)
            leak = (target - layer.old.follow(live, follow)).abs().amax(
                (1, 2, 3)
            ) > 1.0e-10
            undo(live, args, saved)
            errors.extend(
                [
                    float((live - clean).abs().max()),
                    float((target - layer.old.follow(live, follow)).abs().max()),
                ]
            )
            mask = unpack(got)
            counts += [
                int((abs(delta) > 1e-10).sum()),
                int((code != null).sum()),
                int((~mask).sum()),
                int((~mask.any(2)).sum()),
                int((j != b.t.choose(event, direct)).sum()),
                int(leak.sum()),
                int((event.y == 0).sum()),
                int((j != b.t.choose(event, finish(0 * got, ctx))).sum()),
                int((j != b.t.choose(event, finish(null, ctx))).sum()),
            ]
            rec = z.execute(dev, event, j)
            state = model.scan(state, g.evidence(net, k, rec, obs), pair, eps)[1]
    assert max(errors) < 1.0e-10
    return {"counts": counts.tolist(), "error": max(errors), "params": params}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, model.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
