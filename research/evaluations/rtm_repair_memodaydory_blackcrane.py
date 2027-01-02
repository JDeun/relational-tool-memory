"""Coexisting laws in physical rows and a second, response-dependent read."""

import json

import numpy as np
import rtm_repair_memodaydory_fawncrake as learn
import rtm_repair_memodaydory_whitethrush as old
import torch

gen = learn.gen
b, fit, c, z, margin, m, w = gen.b, gen.fit, gen.c, gen.z, gen.margin, old.m, old.w
SEEDS = range(107101001, 107101005)


def subset(event, mask):
    return event._replace(i=event.i[mask], due=event.due[mask])


def decision(net, task, event, post):
    u = gen.d0.util.contraction(post, task, net, event, False)[0]
    return b.t.choose(event, u)


def full(a):
    return 1 + a @ margin.W


def intervene(net, task, event, a, flag=None):
    q = b.e.posterior(net, event)[1]
    t = b.t.target(net, task)
    density, r = margin.parts(a, 8)
    _, delta = margin.bounds(q, t, r)
    scores = gen.d0.util.contraction(q * density[:, gen.d.U], task, net, event, False)[
        0
    ]
    j, safe, _ = margin.rank(scores, event.i, delta)
    if flag is not None:
        flag[:] = b.vec(safe.astype(float))
        safe = flag.numpy() > 0
    need = ~safe
    if need.any():
        density[need] = full(a[need])
        post = gen.d.norm(q[need] * density[need][:, gen.d.U])
        j[need] = decision(net, task[need], subset(event, need), post)
    return j, (a, density, r, safe)


def finish(net, task, record, state):
    a, density, r, safe = state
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
            raw[more] = q[more] * full(a[more])[:, gen.d.U]
    # A certified signed partial measure is not a normalized posterior.
    # Only its four selected signs are consumed.
    raw[~done] = gen.d.norm(raw[~done])
    out = raw @ net.target[b.e.FLIP]
    return out.round(12), done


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
    counts = np.zeros(4, dtype=int)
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
            out, done = finish(net, dev.task, rec, ctx)
            val, ok = finish(net, dev.task, rec, state)
            assert np.array_equal(done, ok) and np.array_equal(out, val)
            truth = b.decode(net, rec, full(a)).round(12)
            assert np.array_equal(
                c.take(out, dev.task) >= 0, c.take(truth, dev.task) >= 0
            )
            logits = fit.a.replay(base, x, y) @ head
            errors.append(float(abs(logits - plain @ head).max()))
            assert torch.equal(logits.sign(), (plain @ head).sign())
            prefix = m.f.prefix(args)[0]
            diff = args[2][:, 7, 0] - w.project(prefix, args[1][:, 7, 0]) - log[0]
            counts += [
                ctx[-1].sum(),
                done.sum(),
                int((diff.abs().amax((1, 2)) > 1e-10).sum()),
                len(j) * 8 + 11 * (~done).sum(),
            ]
            s, _ = learn.update(s, gen.evidence(net, k, rec, obs), pair)
    assert max(errors) < 1.0e-10
    return {"counts": counts.tolist(), "error": max(errors), "pair": pair}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
