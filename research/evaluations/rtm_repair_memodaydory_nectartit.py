"""Keep policy and decoder effects distinct under endogenous observations."""

import json

import numpy as np
import rtm_repair_memodaydory_birchrajah as e
import torch

gen, b, z, learn, fit, m = e.gen, e.b, e.z, e.learn, e.fit, e.m
SEEDS = range(104101001, 104101005)
BASE = ("memory", "raw", "adapter", "no_feedback")
ARMS = (
    BASE
    + ("external", "remove")
    + tuple(a + k for a in ("now_", "future_") for k in BASE)
)


def select(net, k, dev, obs, event, w):
    tab = fit.t.tables(k, w @ gen.P, obs)
    current = gen.reward(net, event, dev, tab)
    bonus = gen.info(gen.joint(net, k, event, obs, w))
    return [b.t.choose(event, t) for t in (current + 0.1 * bonus, current, bonus)]


def block(system, tokens, st, p, anchor, params, arms, primary):
    dev, obs, event = tokens[:3]
    net, _, k = system[3:6]
    first = gen.evidence(net, k, event, obs)
    pre = fit.memory.prefix(tokens[5])
    pair = params["pair"]
    out, act, errors = {}, {}, []
    for index, prefix in enumerate(("", "now_", "future_")):
        w, _ = learn.rates.scan(st[prefix + "memory"], p, first, pair)
        j = select(net, k, dev, obs, event, w)[index]
        record = z.execute(dev, event, j)
        _, state = learn.rates.scan(
            st[prefix + "memory"], p, gen.evidence(net, k, record, obs), pair
        )
        for mode in BASE if prefix else BASE + ("external", "remove"):
            name = prefix + mode
            tab, err = e.channel(system, tokens, w, mode, params, pre)
            errors.append(err)
            out[name] = b.decode(net, record, tab).round(12)
            act[name] = j
            st[name] = state
    return e.grade(dev, out, act, primary, max(errors))


def amend(system, rng, params, u):
    base, head, _, net, rho, k, wires = system
    old, notes = gen.history(rng, wires, u)
    dev, obs, event, x, cue, args, plain = gen.batch(system, rng, u)
    first = gen.evidence(net, k, event, obs)

    def weights(notes):
        p = gen.prior(net, k, old, notes)
        return p, learn.rates.scan(p, p, first, params["pair"])[0]

    j = select(net, k, dev, obs, event, weights(notes)[1])[0]
    rec = z.execute(dev, event, j)
    joint = gen.evidence(net, k, rec, obs)
    req = [i.copy() for i in (old.i, old.j, old.y, old.z, rec.i, rec.j, rec.y, rec.z)]

    def replay(g):
        p, w = weights(g)
        _, state = learn.rates.scan(p, p, joint, params["pair"])
        val = b.vec(m.features(w, rho))
        gain, key = params["key"]
        s, _, reads = m.f.prefix(args)
        last, y, T, idx, _ = learn.route.tail(
            args, s, val, gain, offset=key, terminal=False
        )
        pred = fit.a.replay(base, x, torch.stack([*reads, last], 1)) @ head
        assert (
            torch.equal(pred.sign(), (plain @ head).sign())
            and float(abs(pred - plain @ head).max()) < 1.0e-10
        )
        table = m.read(y.numpy(), cue.numpy())
        answers = b.c.take(b.decode(net, rec, table).round(12), dev.task) >= 0
        return p, w, state, T.numpy(), idx.numpy(), pred.numpy(), table, answers

    edit = notes.copy()
    edit[:40, 0] *= -1
    before = replay(notes)
    after = replay(edit)
    for g, ref in ((notes, before), (edit, after)):
        assert all(np.array_equal(a, q) for a, q in zip(ref, replay(g), strict=True))
        assert all(
            np.array_equal(a, q)
            for a, q in zip(
                req,
                (old.i, old.j, old.y, old.z, rec.i, rec.j, rec.y, rec.z),
                strict=True,
            )
        )
    return [
        int((before[3] != after[3]).any((1, 2, 3)).sum()),
        int((before[4] != after[4]).sum()),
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
        return (rows, params), [amend(system, rng, params, u) for u in (0, 12, 20)]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    pairs, edits = zip(*[trial(s) for s in seeds], strict=True)
    out = e.d.report(pairs, seeds, ARMS)
    out["edits"] = edits
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
