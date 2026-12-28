"""Reuse the partial contraction and pay explicitly for near-tie fallback."""

import json

import numpy as np
import rtm_repair_memodaydory_fawncrake as learn
import rtm_repair_memodaydory_whitethrush as old
import torch

gen = learn.gen
b, fit, c, z, margin, m, w = gen.b, gen.fit, gen.c, gen.z, gen.margin, old.m, old.w
SEEDS = range(107901001, 107901005)


def subset(event, mask):
    return event._replace(i=event.i[mask], due=event.due[mask])


def decision(net, task, event, post):
    u = gen.d0.util.contraction(post, task, net, event, False)[0]
    return b.t.choose(event, u)


def full(a):
    return 1 + a @ margin.W


def partial(a):
    idx = np.argsort(-abs(a), axis=1, kind="stable")
    val = np.take_along_axis(a, idx, 1)
    density = 1 + np.einsum("nk,nkj->nj", val[:, :8], margin.W[idx[:, :8]])
    return density, abs(val[:, 8:]).sum(1), idx[:, 8:], val[:, 8:]


def remaining(density, key, val):
    return density + np.einsum("nk,nkj->nj", val, margin.W[key])


def close(values, event):
    valid = np.arange(8)[None] // 2 != event.i[:, None] // 2
    u = np.sort(np.where(valid, values, -np.inf), axis=1)
    return (u[:, -1] - u[:, -2]) <= margin.PAD


def intervene(net, task, event, a, flag=None):
    q = b.e.posterior(net, event)[1]
    t = b.t.target(net, task)
    density, r, key, val = partial(a)
    _, delta = margin.bounds(q, t, r)
    scores = gen.d0.util.contraction(q * density[:, gen.d.U], task, net, event, False)[
        0
    ]
    j, safe, _ = margin.rank(scores, event.i, delta)
    if flag is not None:
        flag[:] = b.vec(safe.astype(float))
        safe = flag.numpy() > 0
    need = ~safe
    near = np.zeros(len(a), bool)
    if need.any():
        density[need] = remaining(density[need], key[need], val[need])
        post = gen.d.norm(q[need] * density[need][:, gen.d.U])
        event2 = subset(event, need)
        u = gen.d0.util.contraction(post, task[need], net, event2, False)[0]
        j[need] = b.t.choose(event2, u)
        near[need] = close(u, event2)
        if near.any():
            density[near] = full(a[near])
            post = gen.d.norm(q[near] * density[near][:, gen.d.U])
            j[near] = decision(net, task[near], subset(event, near), post)
    return j, (a, density, r, safe, key, val, near)


def finish(net, task, record, state):
    a, density, r, safe, key, val, near = state
    q = b.e.posterior(net, record)[1]
    raw = q * density[:, gen.d.U]
    done = safe.copy()
    if safe.any():
        t = b.t.target(net, task[safe])
        y = (raw[safe, None] @ t)[:, 0]
        e, _ = margin.bounds(q[safe], t, r[safe])
        done[safe] = (abs(y) > e + margin.PAD).all(1)
        more = safe & ~done
        if more.any():
            raw[more] = (
                q[more] * remaining(density[more], key[more], val[more])[:, gen.d.U]
            )
    raw[~done] = gen.d.norm(raw[~done])
    out = raw @ net.target[b.e.FLIP]
    tie = (abs(c.take(out, task)) <= margin.PAD).any(1) & ~near
    if tie.any():
        out[tie] = gen.d.norm(q[tie] * full(a[tie])[:, gen.d.U]) @ net.target[b.e.FLIP]
    return out.round(12), done, tie


def circuit(args, a, net, task, event, pre=None, trace=False):
    s, _, reads = m.f.prefix(args) if pre is None else pre
    q, k, v, _, beta = args
    live = s.clone()
    rows = live.view(len(s), 12, 2)
    rows[:, :11, 0] = b.vec(a)
    j, ctx = intervene(net, task, event, rows[:, :11, 0].numpy(), rows[:, 11, 0])
    delta = live - s
    log = []
    for n in range(3):
        key = k[:, 7, n]
        change = v[:, 7, n] - w.project(live, key)
        if trace:
            log.append(change)
        step = beta[:, 7, n, :, None] * (change + w.project(delta, key))
        live = live + w.outer(key, step)
    last = w.read(live, q[:, 7]) - w.read(delta, q[:, 7])
    last = torch.where((k != 0).any(dim=(1, 2, 4))[..., None], last, 0.0)
    return torch.stack([*reads, last], 1), j, ctx, live, log


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    base, head, _, net, rho, k, wires = system
    pair = learn.calibrate(system, rng)["pair"]
    counts = np.zeros(6, dtype=int)
    errors = []
    for u, v in gen.PATHS:
        old, g = gen.history(rng, wires, u)
        s = learn.reset(gen.prior(net, k, old, g), 35)
        for mode in (u, v, np.where(np.arange(16) < 8, v, u), u):
            dev, obs, event, x, cue, args, plain = gen.batch(system, rng, mode)
            p = learn.prior(s, gen.evidence(net, k, event, obs), pair)
            a = gen.signed(p, rho, cue.numpy())
            y, j, ctx, _, log = circuit(args, a, net, dev.task, event, trace=True)
            j2, state = intervene(net, dev.task, event, a)
            post = gen.d.norm(b.e.posterior(net, event)[1] * full(a)[:, gen.d.U])
            ref = decision(net, dev.task, event, post)
            assert np.array_equal(j, ref) and np.array_equal(j, j2)
            rec = z.execute(dev, event, j)
            out, done, tie = finish(net, dev.task, rec, ctx)
            val, ok, extra = finish(net, dev.task, rec, state)
            assert (
                np.array_equal(tie, extra)
                and np.array_equal(done, ok)
                and np.array_equal(out, val)
            )
            truth = b.decode(net, rec, full(a)).round(12)
            assert np.array_equal(
                c.take(out, dev.task) >= 0, c.take(truth, dev.task) >= 0
            )
            logits = fit.a.replay(base, x, y) @ head
            errors.append(float(abs(logits - plain @ head).max()))
            assert torch.equal(logits.sign(), (plain @ head).sign())
            f0, _, ids, values = partial(a)
            entire = remaining(f0, ids, values)
            util = gen.d0.util.contraction(
                gen.d.norm(b.e.posterior(net, event)[1] * entire[:, gen.d.U]),
                dev.task,
                net,
                event,
                False,
            )[0]
            jall = np.where(close(util, event), ref, b.t.choose(event, util))
            assert np.array_equal(jall, j)
            predicted = c.take(b.decode(net, rec, entire), dev.task)
            expected = c.take(truth, dev.task) >= 0
            assert np.array_equal(
                np.where(abs(predicted) <= margin.PAD, expected, predicted >= 0),
                expected,
            )
            prefix = m.f.prefix(args)[0]
            diff = args[2][:, 7, 0] - w.project(prefix, args[1][:, 7, 0]) - log[0]
            counts += [
                ctx[3].sum(),
                done.sum(),
                int((diff.abs().amax((1, 2)) > 1e-10).sum()),
                len(j) * 8 + 3 * (~done).sum() + 11 * (tie.sum() + ctx[-1].sum()),
                ctx[-1].sum(),
                tie.sum(),
            ]
            s, _ = learn.update(s, gen.evidence(net, k, rec, obs), pair)
    assert max(errors) < 1.0e-10
    return {"counts": counts.tolist(), "error": max(errors), "pair": pair}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
