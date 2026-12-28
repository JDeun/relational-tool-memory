"""Trigger a verification bonus only on disagreement of the top two legal actions."""

import json

import numpy as np
import rtm_repair_memodaydory_quietwren as e
import torch

gen, learn, b, z, route = e.gen, e.learn, e.b, e.z, e.route
SEEDS = range(111101001, 111101005)
ARMS = e.ARMS


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, k = system[3:6]
    first = gen.evidence(net, k, event, obs)
    pre = gen.fit.memory.prefix(tokens[5])
    acts, answers, errors = {}, {}, []
    record = z.execute(dev, event, event.j)
    joint = gen.evidence(net, k, record, obs)
    for name in arms:
        weights = e.scan(st[name], first, name, params)[0]
        _, live, tab, err = e.act(system, tokens, weights, name, pre, params["eps"])
        errors.append(err)
        acts[name] = event.j
        answers[name] = e.finish(net, record, live, tokens[5], tab)
        st[name] = e.scan(st[name], joint, name, params)[1]
    assert np.array_equal(st[primary], st["external"])
    assert np.array_equal(answers[primary], answers["external"])
    return e.grade(dev, answers, acts, primary, max(errors))


def amend(system, rng, params, u):
    base, head, _, net, rho, k, wires = system
    old, notes = gen.history(rng, wires, u)
    dev, obs, event, x, cue, args, plain = gen.batch(system, rng, u)
    first = gen.evidence(net, k, event, obs)
    pair = params["pair"]
    rec = z.execute(dev, event, event.j)
    req = [a.copy() for a in (old.i, old.j, old.y, old.z, rec.i, rec.j, rec.y, rec.z)]

    def replay(g):
        s = learn.reset(gen.prior(net, k, old, g), 35)
        p = learn.scan(s, first, pair, params["eps"])[0]
        y, live, key = route.circuit(
            args, gen.signed(p, rho, cue.numpy()), net, event, params["eps"]
        )
        pred = gen.fit.a.replay(base, x, y) @ head
        assert (
            torch.equal(pred.sign(), (plain @ head).sign())
            and float(abs(pred - plain @ head).max()) < 1e-10
        )
        state = learn.scan(s, gen.evidence(net, k, rec, obs), pair, params["eps"])[1]
        out = e.finish(net, rec, live, args, None)
        return (
            s,
            p,
            state,
            live.numpy(),
            key.numpy(),
            pred.numpy(),
            route.recover(live, args)[1],
            e.c.take(out, dev.task) >= 0,
        )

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
        int(
            (abs(before[i] - after[i]) > 1e-10).reshape(len(before[i]), -1).any(1).sum()
        )
        for i in (3, 4)
    ] + [int((before[6] != after[6]).sum()), int((before[-1] != after[-1]).sum())]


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
