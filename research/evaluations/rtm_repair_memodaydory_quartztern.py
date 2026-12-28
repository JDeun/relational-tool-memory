"""The internal mask selects unordered sign products before scoring legal probes."""

import json

import numpy as np
import rtm_repair_memodaydory_rufousibis as control
import torch

g, key, b, z, model, layer = (
    control.g,
    control.key,
    control.b,
    control.z,
    control.model,
    control.layer,
)
SEEDS = range(114901001, 114901005)
I, J = np.triu_indices(4, 1)
PAIR = g.d.S[:16, I] * g.d.S[:16, J]
SITE = np.arange(4)
OP = np.arange(2)


def prepare(net):
    t = net.target[b.e.FLIP]
    rate = net.rate[b.e.FLIP, :2]
    maps = np.column_stack((t, t * rate[:, 0, None], t * rate[:, 1, None]))
    r = net.rate[16 * OP, OP]
    s = net.rate[48 + 16 * OP, OP]
    return maps, r, s, abs(net.params[0] * net.params[1])


def plan(post, task, event, aux, prune=True):
    maps, r, s, scale = aux
    n = len(post)
    sel = (3 * SITE + task)[:, None]
    t = np.take_along_axis((post @ maps).reshape(n, 3, 12), sel, axis=2)
    due = event.due[:, None, None]
    a = t[:, 1:] * due
    timeout = abs(t[:, :1] - a).sum(-1)
    base = abs(a)
    p = post.reshape(n, 2, 3, 16)
    diff = (
        (p[:, 0, :2] * r[None, :, None] - p[:, 1, :2] * s[None, :, None]) * due * scale
    )
    bound = abs(diff).sum(2, keepdims=True)
    diag = abs(diff.sum(2))
    mask = base < bound + 1.0e-12
    if prune:
        low = (
            timeout[:, :, None]
            + base.sum(2, keepdims=True)
            + np.maximum(0, diag[:, :, None] - base)
        )
        legal = SITE != event.i[:, None, None] // 2
        best = np.where(legal, low, -np.inf).max((1, 2))
        upper = timeout + np.maximum(base, bound).sum(-1)
        mask &= (upper + 1.0e-10 >= best[:, None])[:, :, None]
    return control.pack(mask), (diff, base, timeout, diag)


def selected(code):
    mask = control.unpack(code)
    return mask[:, :, I] | mask[:, :, J]


def finish(code, ctx):
    diff, base, timeout, diag = ctx
    i, o, l = np.where(selected(code))
    m = np.zeros((*base.shape, 4))
    m[:, :, SITE, SITE] = diag[:, :, None]
    if len(i):
        pairs = abs((diff[i, o] * PAIR.T[l]).sum(1))
        m[i, o, I[l], J[l]] = pairs
        m[i, o, J[l], I[l]] = pairs
    total = timeout[:, :, None] + np.maximum(m, base[:, :, :, None]).sum(2)
    return 0.935 * (0.5 + total.transpose(0, 2, 1).reshape(len(code), 8) / 8)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = g.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    params = model.train(system, rng, rate)
    pair, eps = params["pair"], params["eps"]
    aux = prepare(net)
    counts = np.zeros(10, dtype=int)
    errors = []
    for u, v, a in model.PATHS:
        old, notes = layer.history(rng, wires, u, rate)
        state = g.reset(layer.start(net, k, old, notes, params), 35)
        for mode in (u, v, a, u):
            dev, obs, event, x, cue, args, plain = layer.batch(system, rng, mode, rate)
            p = model.scan(state, g.evidence(net, k, event, obs), pair, eps)[0]
            tab = key.full(g.signed(p, rho, cue.numpy()) * (1 - eps)) / 16
            post = control.posterior(net, event, tab)
            code, ctx = plan(post, dev.task, event, aux)
            no, ref = plan(post, dev.task, event, aux, False)
            null = plan(b.e.posterior(net, event)[1], dev.task, event, aux)[0]
            y, live, saved, got = control.circuit(args, code)
            assert np.array_equal(code, got)
            logits = g.fit.a.replay(base, x, y) @ head
            errors.append(float(abs(logits - plain @ head).max()))
            control.undo(live, args, saved)
            full = g.d0.util.contraction(post, dev.task, net, event, False)[0]
            allpairs = finish(np.full_like(code, 255), ctx)
            scores = finish(got, ctx)
            bound = finish(no, ref)
            j = b.t.choose(event, scores)
            oracle = b.t.choose(event, full)
            allow = np.arange(8)[None] // 2 != event.i[:, None] // 2
            ordered = np.sort(np.where(allow, full, -np.inf), axis=1)
            near = ordered[:, -1] - ordered[:, -2] < 1.0e-10
            errors.extend(
                [
                    float(abs(full - allpairs).max()),
                    float(abs(full - bound).max()),
                    float(
                        abs(
                            ordered[:, -1] - np.where(allow, scores, -np.inf).max(1)
                        ).max()
                    ),
                ]
            )
            counts += [
                int(selected(no).sum()),
                int(selected(got).sum()),
                int((j != oracle).sum()),
                int(((j != oracle) & ~near).sum()),
                int(near.sum()),
                int((code != null).sum()),
                int((j != b.t.choose(event, finish(0 * code, ctx))).sum()),
                int((j != b.t.choose(event, finish(null, ctx))).sum()),
                int((~selected(got).any(-1)).sum()),
                int((~selected(got).any((1, 2))).sum()),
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
