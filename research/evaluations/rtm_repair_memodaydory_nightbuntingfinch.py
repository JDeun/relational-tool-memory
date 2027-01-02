"""Separate present action, terminal decision and accumulated evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_prairiepipit as world
import torch

core, model, e, g, b, z, law = (
    world.core,
    world.model,
    world.e,
    world.g,
    world.b,
    world.z,
    world.law,
)
SEEDS = range(123301001, 123301005)


def score(dev, val):
    truth, side, seen = g.c.query(dev, dev.task)
    pred = g.c.infer(g.c.take(val.round(12), dev.task), side, seen)
    hit = truth == pred
    return np.r_[hit.sum((0, 1)), hit.all(-1).sum()], hit.all(-1)


def probe(system, par, pre, ctx, tokens, which, fixed):
    net, rho, k = system[3:6]
    dev, obs, event, row, inputs = tokens
    p, h, _, r = law.advance(ctx, g.evidence(net, k, event, obs), par)
    conf = e.gate.trust(p, h, r, row.reshape(len(p), 8), par)
    tab = e.live.predict(p, rho, inputs, par, True)
    view = core.prepare(pre, event)
    tables = [np.full_like(tab, 1 / 16), world.blend(tab, conf)]
    actions = [
        event.j
        if fixed
        else b.t.choose(event, core.Channel(pre, view, t).score(dev.task, event))
        for t in tables
    ]
    out = []
    recs = []
    for j in actions:
        rec = z.execute(dev, event, j)
        recs.append(rec)
        for t in tables:
            out.append(score(dev, core.Channel(pre, view, t).update(rec))[0])
    same = actions[0] == actions[1]
    assert np.array_equal(recs[0].z[same], recs[1].z[same])
    if fixed:
        assert np.array_equal(out[:2], out[2:])
    after = law.advance(ctx, g.evidence(net, k, recs[which], obs), par)[2]
    return (
        after,
        np.array(out),
        np.array([int((~same).sum()), int((recs[0].z != recs[1].z).sum())]),
    )


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = e.live.prepare(seed, rng)
    base, head, _, net, _, k, wires = system
    par = world.train(system, D, rng, rate)
    pre = core.setup(net)
    rows = []
    for path in world.paths():
        past, notes, blocks = world.draw(rng, wires, path, rate, False)
        st = [law.start(g.evidence(net, k, past, notes), par)] * 4
        totals = np.zeros((4, 4, 3), int)
        changes = np.zeros((4, 2), int)
        for dev, obs, event, x, _, _ in blocks:
            _, v, row, _, _ = model.representation(base, head, x)
            cue = model.cue(v.numpy(), x[:, -1, :4].numpy(), par)
            assert np.array_equal(cue, obs)
            tokens = (dev, obs, event, row, cue)
            for i in range(4):
                st[i], a, c = probe(system, par, pre, st[i], tokens, i % 2, i > 1)
                totals[i] += a
                changes[i] += c
            assert np.array_equal(st[2][0], st[3][0]) and st[2][1] == st[3][1]
            assert np.array_equal(totals[2], totals[3])
        rows.append([totals[:3].tolist(), changes[:2].tolist()])
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
