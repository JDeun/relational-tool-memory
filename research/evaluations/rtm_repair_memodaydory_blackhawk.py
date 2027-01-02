"""The updated trust slot is consumed without subtracting a key increment."""

import json

import numpy as np
import rtm_repair_memodaydory_brownsnipe as gen
import rtm_repair_memodaydory_roseplover as prev
import torch

m, w, b, z, c, fit = prev.m, prev.w, gen.b, gen.z, gen.c, gen.fit
frame, payload, dot, full, choose, score = (
    prev.frame,
    prev.payload,
    prev.dot,
    prev.full,
    prev.choose,
    prev.score,
)
SEEDS = range(110701001, 110701005)


def response(s, mode="memory", coin=None):
    u = 0.65 * s / (1 + abs(s))
    if mode == "flip":
        return -u
    if mode == "zero":
        return 0 * u
    if mode == "fixed":
        return np.full_like(u, 0.1)
    if mode == "random":
        return coin * abs(u)
    return u


def external(net, event, a, args, eps, mode="memory", coin=None):
    a = a.round(9)
    s = score(net, event, a)
    x = (args[4][:, 7, 1:, 3, None] * args[2][:, 7, 1:, 3]).numpy()
    gain = (x[:, :, 0] ** 2 / (0.01 + (x**2).sum(2))).sum(1)
    mass = np.clip(1 - eps + response(s, mode, coin) * gain, 0, 1).round(9)
    return a * mass[:, None], mass


def recover(live, args):
    n = frame(args[0][:, 7])[2]
    data = payload(live, n).flatten(1).numpy().round(9)
    mass = np.clip(data[:, 12], 0, 1)
    return data[:, :11] * mass[:, None], mass


def circuit(args, a, net, event, eps, pre=None, mode="memory", coin=None):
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
    data[:, 12] = 1 - eps
    live = w.outer(e, w.project(state, e)) + n @ data.view(len(state), 4, 2, 2)
    del data
    for j in range(3):
        mem = payload(live, n)
        clean = w.project(live, e) * r
        r, e, n = frame(ps[j + 1])
        key = e * dot(keys[:, j], e)
        value = rates[:, j] * values[:, j]
        if j:
            x = value[:, 3]
            scale = b.vec(response(mem[:, 2, 1, 1].numpy().round(9), mode, coin))
            delta = scale * x[:, 0] / (0.01 + (x * x).sum(1))
            key[:, 3] += delta[:, None] * n[:, 3, :, 0]
            if j == 1:
                used = key
        live = w.outer(e, clean / r.clamp_min(1e-30)) + n @ mem + w.outer(key, value)
    last = torch.where(
        (k != 0).any(dim=(1, 2, 4))[..., None], w.read(live, q[:, 7]), 0.0
    )
    return torch.stack([*reads, last], 1), live, used


def unroll(s, args, i):
    _q, k, v, g, beta = args
    if i != 7:
        s = s * g[:, i, :, None, None]
    for j in range(3):
        key = k[:, i, j]
        val = v[:, i, j] - w.project(s, key)
        s = s + w.outer(key, beta[:, i, j, :, None] * val)
    return s


def future(live, clean, args):
    a = unroll(live, args, 0)
    b = unroll(clean, args, 0)
    y = w.read(a - b, args[0][:, 0])
    return int((y.abs().amax((1, 2)) > 1.0e-10).sum())


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    params = gen.calibrate(system, rng)
    pair, eps = params["pair"], params["eps"]
    counts = np.zeros((4, 4), dtype=int)
    errors = []
    leaks = 0
    for u, v in gen.PATHS:
        past, g = gen.history(rng, wires, u)
        s = gen.reset(gen.prior(net, k, past, g), 35)
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            p = gen.scan(s, gen.evidence(net, k, event, obs), pair, eps)[0]
            a = gen.signed(p, rho, cue.numpy())
            pre = m.f.prefix(args)
            clean = unroll(pre[0], args, 7)
            coin = rng.choice([-1.0, 1.0], size=len(p))
            for idx, variant in enumerate(
                ("memory", "flip", "zero", "fixed", "random")
            ):
                y, live, key = circuit(args, a, net, event, eps, pre, variant, coin)
                pred = fit.a.replay(base, x, y) @ head
                errors.append(float(abs(pred - plain @ head).max()))
                assert torch.equal(pred.sign(), (plain @ head).sign())
                coeff, trust = recover(live, args)
                direct, ref = external(net, event, a, args, eps, variant, coin)
                assert np.array_equal(coeff, direct) and np.array_equal(trust, ref)
                tab = full(coeff)
                j = choose(net, event, dev, tab)
                if idx == 0:
                    rec = z.execute(dev, event, j)
                    new = gen.batch(system, rng, u)[5]
                    leaks += future(live, clean, new)
                ans = c.take(b.decode(net, rec, tab).round(12), dev.task) >= 0
                if idx == 0:
                    j0, mass0, key0, y0 = j, trust, key, ans
                else:
                    counts[idx - 1] += [
                        int(((key0 - key).abs().amax((1, 2)) > 1e-10).sum()),
                        int((mass0 != trust).sum()),
                        int((j0 != j).sum()),
                        int((ans != y0).sum()),
                    ]
            s = gen.scan(s, gen.evidence(net, k, rec, obs), pair, eps)[1]
    assert max(errors) < 1.0e-10
    return {
        "counts": counts.tolist(),
        "error": max(errors),
        "leak": leaks,
        "params": params,
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
