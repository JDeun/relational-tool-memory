"""Separate the next action after a one-time switch from an end-to-end policy."""

import json

import numpy as np
import rtm_repair_memodaydory_fenchough as engine
import rtm_repair_memodaydory_malachitekite as learnt
import torch

fit = learnt.fit
base = fit.base
g = base.g
SEEDS = range(136501001, 136501005)
RATES = (0.065, 0.105, 0.175, 0.275)


def paths():
    return [(23 + i, 23 + (i + 5) % 12, 23 + (i + 8) % 12) for i in range(12)]


def draw(rng, sr, wires, path, rate, shared):
    u, v, w = path
    past, notes = base.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, w, u):
        dev, obs = base.layer.data.draw(rng, wires, mode, rate)
        event = g.start(rng, dev)
        event = event._replace(
            due=event.due * rng.choice([0.54, 0.77, 0.91], len(event.i))
        )
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = engine.b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future, base.world.ranks(sr)))
    return past, notes, blocks


def pair(system, par, ctx, one, two, pre, probe):
    def token(x):
        return (*x[:3], x[-1])

    own = int(not probe["eh"])
    assert fit.CODES[own] == base.choose(base.decode(ctx[3]), par, "memory")
    states, v, _, act = fit.play(
        system, pre, par, token(one), [(code, ctx) for code in fit.CODES]
    )
    assert int((act[0] != act[1]).sum()) == probe["changed"]
    _, u, _, log = fit.play(system, pre, par, token(two), [("ee", p) for p in states])
    h = fit.grade(one[0], v)
    d = h[own][0] - h[1 - own][0]
    win, loss = probe["now"][3]
    assert d == win - loss
    ok = fit.grade(two[0], u)
    truth, side, reading = g.c.query(two[0], two[0].task)

    def hits(x):
        return (
            g.c.infer(g.c.take(x.round(12), two[0].task), side, reading) == truth
        ).all(-1)

    delta = engine.differences(hits(u[own][0]), hits(u[1 - own][0]))
    assert delta[0] - delta[1] == ok[own][0] - ok[1 - own][0]
    return {
        "now": [win, loss],
        "fixed": delta,
        "adaptive": probe["later"][-1],
        "requests": [
            probe["changed"],
            int((log[0] != log[1]).sum()),
            probe["changes"][-1],
        ],
    }


def indices(n):
    assert n > 0 and n % 2 == 0
    return list(range(0, n, 2))


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = base.live.prepare(seed, rng)
    sr = np.random.default_rng(seed + 10000)
    par = fit.train(system, D, seed, rate)
    rnd = np.random.default_rng(seed + 60000)
    rows = []
    for j, seq in enumerate(paths()):
        past, notes, blocks = draw(rng, sr, system[-1], seq, rate, j % 2 == 0)
        test = engine.verify(system, D, par, past, notes, blocks, rnd)
        view = engine.View(system, "memory_keep", True)
        trace = engine.chain(view, par, past, notes, blocks, None, True)[0]
        start = base.restart(
            base.layer3.posterior(g.evidence(system[3], system[5], past, notes), par),
            par,
        )
        result = []
        for i in indices(len(blocks)):
            ctx = start if not i else trace[i - 1][8:13]
            item = test["probes"][i]
            v = pair(
                system, par, ctx, blocks[i], blocks[i + 1], view.pre, item["routes"]
            )
            v.update(group=item["group"], fixes=item["fixes"], moves=item["moves"])
            result.append(v)
        rows.append({"edit": test["edit"], "pairs": result})
    return {"rows": rows, "calibration": par["calibration"]}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
