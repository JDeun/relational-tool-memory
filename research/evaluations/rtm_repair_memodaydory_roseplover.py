"""Steer actual subsequent keys in the plane perpendicular to a backward query."""

import json

import numpy as np
import rtm_repair_memodaydory_alderlark as learn
import rtm_repair_memodaydory_whitethrush as old
import torch

gen = learn.gen
b, fit, c, z, m, w = gen.b, gen.fit, gen.c, gen.z, old.m, old.w
SEEDS = range(108901001, 108901005)


def frame(p):
    r = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
    e = torch.where(r > 0, p / r.clamp_min(1e-30), p.new_tensor([1, 0, 0]))
    u = torch.eye(3, dtype=p.dtype)[e.abs().argmin(-1)]
    a = torch.nn.functional.normalize(torch.linalg.cross(e, u), dim=-1)
    return r, e, torch.stack([a, torch.linalg.cross(e, a)], -1)


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


def score(net, event, a):
    q = b.e.posterior(net, event)[1]
    return (a * (q @ gen.env.W.T)).sum(1).round(9)


def trust(a, v):
    return a * np.where(v[:, None] < 0, 0.5, 1.0)


def external(net, event, a):
    a = a.round(9)
    return trust(a, score(net, event, a))


def full(a):
    return 1 + a @ gen.W


def payload(live, n):
    return n.transpose(-1, -2) @ live


def sign(c):
    u = c[:, 2, 1, 1].numpy().round(9)
    return b.vec(np.where(u < 0, -0.25, 0.25))[:, None, None], u


def recover(live, args):
    q, _, v, _, beta = args
    n = frame(q[:, 7])[2]
    data = payload(live, n)
    s, u = sign(data)
    data[:, :, 0] -= s * (beta[:, 7, 1:, :, None] * v[:, 7, 1:]).sum(1)
    return trust(data.flatten(1)[:, :11].numpy().round(9), u)


def circuit(args, a, net, event, pre=None, flip=False):
    state, _, reads = m.f.prefix(args) if pre is None else pre
    q, k, v, _, beta = args
    keys, values, rates = k[:, 7], v[:, 7], beta[:, 7, :, :, None]
    ps = [q[:, 7]]
    for j in (2, 1, 0):
        key = keys[:, j]
        ps.insert(0, ps[0] - rates[:, j] * key * dot(key, ps[0]))
    r, e, n = frame(ps[0])
    data = state.new_zeros((len(state), 16))
    data[:, :11] = b.vec(a.round(9))
    data[:, 11] = b.vec(score(net, event, data[:, :11].numpy()))
    live = w.outer(e, w.project(state, e)) + n @ data.view(len(state), 4, 2, 2)
    del data
    for j in range(3):
        c = payload(live, n)
        if j == 1 and flip:
            live = live.clone()
            live[:, 2, :, 1] -= 2 * n[:, 2, :, 1] * c[:, 2, 1, 1, None]
            c = payload(live, n)
        clean = w.project(live, e) * r
        r, e, n = frame(ps[j + 1])
        key = e * dot(keys[:, j], e)
        if j:
            key = key + sign(c)[0] * n[:, :, :, 0]
            if j == 1:
                used = key
        live = (
            w.outer(e, clean / r.clamp_min(1e-30))
            + n @ c
            + w.outer(key, rates[:, j] * values[:, j])
        )
    last = torch.where(
        (k != 0).any(dim=(1, 2, 4))[..., None], w.read(live, q[:, 7]), 0.0
    )
    return torch.stack([*reads, last], 1), live, used


def choose(net, event, dev, tab):
    post = gen.d.norm(b.e.posterior(net, event)[1] * tab[:, gen.d.U])
    u = gen.d0.util.contraction(post, dev.task, net, event, False)[0]
    return b.t.choose(event, u)


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    pair = learn.calibrate(system, rng)["pair"]
    counts = np.zeros(5, dtype=int)
    errors = []
    for u, v in gen.PATHS:
        past, g = gen.history(rng, wires, u)
        s = learn.reset(gen.prior(net, k, past, g), 35)
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            p = learn.scan(s, gen.evidence(net, k, event, obs), pair)[0]
            a = gen.signed(p, rho, cue.numpy())
            y, live, key = circuit(args, a, net, event)
            yf, flipped, other = circuit(args, a, net, event, flip=True)
            n = frame(args[0][:, 7])[2]
            empty = live - n @ payload(live, n)
            out = recover(live, args)
            ref = external(net, event, a)
            assert np.array_equal(ref, out)
            tab = full(out)
            j = choose(net, event, dev, tab)
            assert np.array_equal(j, choose(net, event, dev, full(ref)))
            rec = z.execute(dev, event, j)

            def result(tab, net=net, rec=rec, dev=dev):
                return c.take(b.decode(net, rec, tab).round(12), dev.task) >= 0

            ans = result(full(recover(live, args)))
            assert np.array_equal(ans, result(full(ref)))
            # Erase only the relation; retain public increments and agreement slot.
            data = payload(empty, n)
            data[:, 2, 1, 1] = payload(live, n)[:, 2, 1, 1]
            data[:, :, 0] = sign(data)[0] * (
                args[4][:, 7, 1:, :, None] * args[2][:, 7, 1:]
            ).sum(1)
            erase = recover(empty + n @ data, args)
            assert not erase.any()
            fliptab = full(recover(flipped, args))
            for read in (y, yf):
                logits = fit.a.replay(base, x, read) @ head
                errors.append(float(abs(logits - plain @ head).max()))
                assert torch.equal(logits.sign(), (plain @ head).sign())
            counts += [
                (score(net, event, a.round(9)) < 0).sum(),
                int(((key - other).abs().amax((1, 2)) > 1e-10).sum()),
                (j != choose(net, event, dev, fliptab)).sum(),
                (ans != result(fliptab)).sum(),
                (ans != result(full(erase))).sum(),
            ]
            s = learn.scan(s, gen.evidence(net, k, rec, obs), pair)[1]
    assert max(errors) < 1e-10
    return {"counts": counts.tolist(), "error": max(errors), "pair": pair}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
