"""Revalidate after every device. Preserve the original request ledger."""

import json

import numpy as np
import rtm_repair_memodaydory_blackruff as e
import torch

gen, b, z, learn, fit, m = e.gen, e.b, e.z, e.learn, e.fit, e.m
SEEDS = range(102501001, 102501005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "no_feedback",
    "remove",
    "batch",
    "batch_raw",
    "batch_adapter",
    "late",
    "late_raw",
    "late_adapter",
)


def stream(p, rows, anchor):
    survival = 0.75 ** (1 / 16)
    paths = []
    for row in rows:
        w = survival * p + (1 - survival) * anchor
        paths.append(w)
        p = fit.prob.unit(w * row)
    return np.stack(paths), p


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, k = system[3:6]
    rec = z.execute(dev, event, event.j)
    first = gen.evidence(net, k, event, obs)
    joint = gen.evidence(net, k, rec, obs)
    states, new = stream(st[primary], joint, anchor)
    pooled = fit.pool.pooled(st["batch"], joint, anchor)
    late = fit.pool.pooled(st["batch"], first, anchor)
    pre = fit.memory.prefix(tokens[5])
    out, act, errors = {}, {}, []
    for name in arms:
        key = name.split("_", 1)[-1] if name.startswith(("batch_", "late_")) else name
        delayed = name.startswith("late")
        old = delayed or name.startswith("batch")
        if key in ("batch", "late"):
            key = "memory"
        w = (late[:-1] if delayed else pooled[:-1]) if old else states
        tab, error = e.channel(system, tokens, w, key, params, pre)
        errors.append(error)
        out[name] = b.decode(net, rec, tab).round(12)
        act[name] = event.j
        st[name] = pooled[-1] if old else new
    return e.grade(dev, out, act, primary, max(errors))


def amend(system, rng, params, u):
    base, head, _, net, rho, k, wires = system
    old, notes = gen.history(rng, wires, u)
    dev, obs, event, x, cue, args, plain = gen.batch(system, rng, u)
    rec = z.execute(dev, event, event.j)
    joint = gen.evidence(net, k, rec, obs)
    req = [i.copy() for i in (old.i, old.j, rec.i, rec.j)]

    def replay(g):
        p = gen.prior(net, k, old, g)
        w, state = stream(p, joint, learn.anchor(p))
        val, gain = learn.encode(m.features(w, rho), params["memory"])
        s, _, reads = m.f.prefix(args)
        last, y, T, _ = m.tail(args, s, val, gain)
        pred = fit.a.replay(base, x, torch.stack([*reads, last], 1)) @ head
        assert (
            torch.equal(pred.sign(), (plain @ head).sign())
            and float(abs(pred - plain @ head).max()) < 1.0e-10
        )
        table = m.read(y.numpy(), cue.numpy())
        answers = b.c.take(b.decode(net, rec, table).round(12), dev.task) >= 0
        return p, w, state, T.numpy(), y.numpy(), table, answers

    edit = notes.copy()
    edit[:32, 0] *= -1
    before = replay(notes)
    after = replay(edit)
    for g, ref in ((notes, before), (edit, after)):
        assert all(np.array_equal(a, q) for a, q in zip(ref, replay(g), strict=True))
        assert all(
            np.array_equal(a, q)
            for a, q in zip(req, (old.i, old.j, rec.i, rec.j), strict=True)
        )
    return [
        int((before[3] != after[3]).any((1, 2, 3)).sum()),
        int((before[6] != after[6]).sum()),
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = learn.calibrate(system, rng)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        rows = [
            e.assess(system, rng, u, v, cut, params, ARMS, "memory", block)
            for (u, v), cut in zip(gen.PATHS, cuts, strict=True)
        ]
        return (rows, params), [amend(system, rng, params, u) for u in (0, 12, 20)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    pairs, edits = zip(*[trial(s) for s in seeds], strict=True)
    out = e.d.report(pairs, seeds, ARMS)
    out["edits"] = edits
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
