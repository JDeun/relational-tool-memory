"""Transport only the terminal projection; marginalize exactly on edge hazards."""

import json

import numpy as np
import rtm_repair_memodaydory_blackhawk as base
import torch

gen, m, w, b, z = base.gen, base.m, base.w, base.b, base.z
SEEDS = range(111501001, 111501005)


def init(p, pair):
    h, r = pair
    return p if h == 0 or r == 0 or r == 1 else gen.reset(p, 35)


def scan(s, like, pair, eps):
    if s.ndim == 2:
        return gen.scan(s, like, pair, eps)
    h, r = gen.before.rule(pair, True)
    if h != 0 and r not in (0.0, 1.0):
        raise ValueError("need joint")
    h = h * (1 - r)
    w = gen.before.FAMILY
    rows = []
    cost = 0.0
    for v in (16 * (1 - eps)) * like + eps:
        p = (1 - h) * s + h * w
        rows.append(p)
        post = p * v
        scale = post.sum()
        s = post / scale
        cost -= np.log(scale)
    return np.array(rows), s, float(cost)


def circuit(args, a, net, event, eps, pre=None):
    state, _, reads = m.f.prefix(args) if pre is None else pre
    q, k, v, _, beta = args
    keys, values, rates = k[:, 7], v[:, 7], beta[:, 7, :, :, None]
    p = q[:, 7]
    r, e, n = base.frame(p)
    r = r.clamp_min(1.0e-30)
    multiples = []
    for j in (2, 1, 0):
        key = keys[:, j]
        proj = base.dot(key, p)
        multiples.insert(0, proj / r)
        p = p - rates[:, j] * key * proj
    multiples[-1] = base.dot(keys[:, 2], e)
    data = state.new_zeros((len(state), 16))
    data[:, :11] = b.vec(a.round(9))
    data[:, 11] = b.vec(base.score(net, event, data[:, :11].numpy()))
    data[:, 12] = 1 - eps
    live = w.outer(e, w.project(state, p) / r) + n @ data.view(len(state), 4, 2, 2)
    del data
    for j in range(3):
        key = e * multiples[j]
        value = rates[:, j] * values[:, j]
        if j:
            signal = base.dot(live[:, 2, :, 1], n[:, 2, :, 1])[:, 0]
            x = value[:, 3]
            scale = b.vec(base.response(signal.numpy().round(9)))
            delta = scale * x[:, 0] / (0.01 + (x * x).sum(1))
            key[:, 3] += delta[:, None] * n[:, 3, :, 0]
            if j == 1:
                used = key
        live = live + w.outer(key, value)
    last = torch.where(
        (k != 0).any(dim=(1, 2, 4))[..., None], w.read(live, q[:, 7]), 0.0
    )
    return torch.stack([*reads, last], 1), live, used


def checkfilter(p, like, pair, eps):
    errors = []
    for seq in [like, np.vstack([like[:16, ::-1], like[16:]])]:
        a, sa, l = scan(init(p, pair), seq, pair, eps)
        b, sb, ll = gen.scan(gen.reset(p, 35), seq, pair, eps)
        v = sa if sa.ndim == 1 else sa.sum(0)
        errors.extend(
            [
                float(abs(a - b).max()),
                float(abs(l - ll)),
                float(abs(v - sb.sum(0)).max()),
            ]
        )
    return max(errors)


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    model, head, _, net, rho, k, wires = system
    params = gen.calibrate(system, rng)
    pair, eps = params["pair"], params["eps"]
    errors = []
    gaps = []
    for u, v in gen.PATHS:
        past, g = gen.history(rng, wires, u)
        prior = gen.prior(net, k, past, g)
        s = init(prior, pair)
        likes = []
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            p = scan(s, gen.evidence(net, k, event, obs), pair, eps)[0]
            a = gen.signed(p, rho, cue.numpy())
            y, live, _ = circuit(args, a, net, event, eps)
            ref, other, _ = base.circuit(args, a, net, event, eps)
            outputs = []
            for read in (y, ref):
                pred = gen.fit.a.replay(model, x, read) @ head
                errors.append(float(abs(pred - plain @ head).max()))
                assert torch.equal(pred.sign(), (plain @ head).sign())
            errors.append(float(abs(live - other).max()))
            for final in (live, other):
                tab = base.full(base.recover(final, args)[0])
                j = base.choose(net, event, dev, tab)
                rec = z.execute(dev, event, j)
                outputs.append(
                    (j, gen.c.take(b.decode(net, rec, tab).round(12), dev.task) >= 0)
                )
            assert all(np.array_equal(x1, x2) for x1, x2 in zip(*outputs, strict=True))
            likes.append(gen.evidence(net, k, rec, obs))
            s = scan(s, likes[-1], pair, eps)[1]
        for pr in [pair, (0.0, 0.5), (0.5, 1.0), (0.5, 0.0), (0.5, 0.5)]:
            gaps.append(checkfilter(prior, np.vstack(likes), pr, eps))
    assert max(errors + gaps) < 1.0e-10
    return {
        "error": max(errors),
        "gap": max(gaps),
        "params": params,
        "size": int(s.size),
    }


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
