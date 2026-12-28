"""Trigger a verification bonus only on disagreement of the top two legal actions."""

import json

import numpy as np
import rtm_repair_memodaydory_redthrush as e
import torch

gen, learn, b, z, route = e.gen, e.learn, e.b, e.z, e.route
SEEDS = range(107501001, 107501005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "remove",
    "no_feedback",
    "single",
    "matched",
)


def verify(net, k, dev, event, p, bits, density, j):
    q = b.e.posterior(net, event)[1]
    laws = k[gen.f.index(bits)] @ gen.P.T
    prob = p * ((q[:, None] @ laws[:, gen.d.U])[:, 0])
    ids = np.argsort(-prob.round(13), axis=1, kind="stable")[:, :2]
    post = []
    acts = []
    for col in ids.T:
        tab = laws[np.arange(len(p)), :, col]
        h = gen.d.norm(q * tab[:, gen.d.U])
        post.append(h)
        acts.append(route.decision(net, dev.task, event, h))
    diff = acts[0] != acts[1]
    out = j.copy()
    if diff.any():
        sub = route.subset(event, diff)
        t = b.t.possible(net, sub)
        tv = 0.5 * abs(t @ (post[0] - post[1])[diff, None, :, None]).sum(2)[:, :, 0]
        pooled = gen.d.norm(q[diff] * density[diff][:, gen.d.U])
        u = gen.d0.util.contraction(pooled, dev.task[diff], net, sub, False)[0]
        out[diff] = b.t.choose(sub, u + 0.05 * tv)
    return out, diff


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, k = system[3:6]
    first = gen.evidence(net, k, event, obs)
    pre = gen.fit.memory.prefix(tokens[5])
    acts, answers, errors = {}, {}, []
    for name in arms:
        pair = e.pair(name, params)
        weights = learn.prior(st[name], first, pair)
        j, ctx, tab, err = e.act(system, tokens, weights, name, pre)
        errors.append(err)
        if name in ("memory", "external", "matched"):
            density = route.full(ctx[0]) if ctx is not None else tab
            bits = tokens[4].numpy() if ctx is not None else obs
            j, _ = verify(net, k, dev, event, weights, bits, density, j)
        record = z.execute(dev, event, j)
        acts[name] = j
        if ctx is None:
            answers[name] = b.decode(net, record, tab).round(12)
        else:
            answers[name] = route.finish(net, dev.task, record, ctx)[0]
        st[name] = learn.update(st[name], gen.evidence(net, k, record, obs), pair)[0]
    assert np.array_equal(st[primary], st["external"])
    assert np.array_equal(answers[primary], answers["external"])
    return e.grade(dev, answers, acts, primary, max(errors))


def amend(system, rng, params, u):
    base, head, _, net, rho, k, wires = system
    old, notes = gen.history(rng, wires, u)
    dev, obs, event, x, cue, args, plain = gen.batch(system, rng, u)
    first = gen.evidence(net, k, event, obs)
    pair = params["pair"]

    def read(g):
        s = learn.reset(gen.prior(net, k, old, g), 35)
        p = learn.prior(s, first, pair)
        a = gen.signed(p, rho, cue.numpy())
        y, j, ctx, live, _ = route.circuit(args, a, net, dev.task, event)
        pred = gen.fit.a.replay(base, x, y) @ head
        assert (
            torch.equal(pred.sign(), (plain @ head).sign())
            and float(abs(pred - plain @ head).max()) < 1e-10
        )
        return s, p, j, ctx, live.numpy(), pred.numpy()

    _, p, j0, ctx, *_ = read(notes)
    j, disagree = verify(net, k, dev, event, p, cue.numpy(), route.full(ctx[0]), j0)
    rec = z.execute(dev, event, j)
    req = [a.copy() for a in (old.i, old.j, old.y, old.z, rec.i, rec.j, rec.y, rec.z)]

    def replay(g):
        s, p, _, ctx, matrix, y = read(g)
        state, _ = learn.update(s, gen.evidence(net, k, rec, obs), pair)
        out, done = route.finish(net, dev.task, rec, ctx)
        return s, p, state, matrix, y, ctx[-1], done, e.c.take(out, dev.task) >= 0

    edited = notes.copy()
    edited[:40, 0] *= -1
    before, after = replay(notes), replay(edited)
    for data, ref in [(notes, before), (edited, after)]:
        assert all(np.array_equal(a, v) for a, v in zip(ref, replay(data), strict=True))
        assert all(
            np.array_equal(a, v)
            for a, v in zip(
                req,
                (old.i, old.j, old.y, old.z, rec.i, rec.j, rec.y, rec.z),
                strict=True,
            )
        )
    return [
        int(disagree.sum()),
        int((j != j0).sum()),
        int((before[3] != after[3]).any((1, 2, 3)).sum()),
        int((before[6] != after[6]).sum()),
        int((before[-1] != after[-1]).sum()),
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
        return (rows, params), [amend(system, rng, params, u) for u in (0, 22, 25)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    pairs, edits = zip(*[trial(s) for s in seeds], strict=True)
    out = e.d.report(pairs, seeds, ARMS)
    out["edits"] = edits
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
