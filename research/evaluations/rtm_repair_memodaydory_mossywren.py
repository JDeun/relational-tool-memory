"""Compare the routed layer to an expanded posterior and matched compressed controls."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_twilightauk as layer3
import torch

world, model, core, e, basecase = (
    layer3.world,
    layer3.model,
    layer3.core,
    layer3.e,
    layer3.basecase,
)
d, cell, g, law, b, z, layer, live = e.d, e.cell, e.g, e.law, e.b, e.z, e.layer, e.live
SEEDS = range(125101001, 125101005)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "long",
    "recent",
    "remove",
    "forget",
    "swap",
    "no_long",
    "no_recent",
    "reverse",
    "output",
)


def build(name, system, par, pre, view, ctx, cue, first, row, s, q):
    rho, _k = system[4:6]
    if name in ("raw", "adapter"):
        p, h, _, a = law.advance(ctx, first, par)
        tab = basecase.plan(
            name, system, par, pre, view, p, h, a, None, (cue, row, None, None)
        )[0]
        return tab, core.Channel(pre, view, tab)
    slot = (s, q, row) if name == "memory" else None
    table, _, code = layer3.plan(ctx, par, rho, cue, name, slot)
    if slot is not None:
        bank = basecase.State(pre, view, np.broadcast_to(code, (len(cue), 4, 2)))
        bank.install(table)
    else:
        bank = core.Channel(pre, view, table)
    return table, bank


def update(name, bank, rec):
    val = bank.update(rec)
    return bank.answer() if name == "memory" else val


def advance(name, ctx, first, like, par):
    if name in ("raw", "adapter"):
        return law.advance(ctx, like, par)[2]
    return layer3.finish(ctx, first, like, par)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    net, _rho, k = system[3:6]
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _, pre = reader
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    records, out, actlog = {}, {}, {}
    err = 0.0
    for name in arms:
        ctx = st[name]
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank = build(name, system, params, pre, view, ctx, cue, first, row, s, q)
        if fixed or name == "output":
            j = event.j
        elif name == "full":
            post = cell.direct(cell.posterior(net, event), tab)
            j = b.t.choose(event, cell.score(net, post, dev, event))
        else:
            j = b.t.choose(event, bank.score(dev.task, event))
        actlog[name] = j
        sig = j.tobytes()
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = rec, g.evidence(net, k, rec, obs)
        rec, like = records[sig]
        if name == "memory":
            miss = rec.z == 0
        if name == "full":
            val = cell.answer(net, cell.direct(cell.posterior(net, rec), tab))
        else:
            val = update(name, bank, rec)
        out[name] = val.round(12)
        if name in ("external", "full", "table"):
            assert np.array_equal(j, actlog["memory"])
            err = max(err, float(abs(out[name] - out["memory"]).max()))
            assert np.array_equal(out[name] >= 0, out["memory"] >= 0)
        st[name] = advance(name, ctx, first, like, params)
    assert err < 1.0e-10
    return (*d.e.grade(dev, out, actlog, primary, err), miss)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = world.pressure(g.start(rng, dev), rng)
    x, _ = g.l.extended(rng, obs, 8)
    u, v, row, _, s, q = layer3.representation(base, head, x)
    return (
        dev,
        obs,
        event,
        x[:, -1, :4].numpy(),
        (u @ d0).sign().numpy(),
        row,
        v.numpy(),
        s,
        q,
    )


def assess(
    system,
    rng,
    u,
    v,
    shift,
    cut,
    params,
    rate,
    fixed,
    arms=ARMS,
    primary="memory",
    executor=block,
):
    net, _, k, wires = system[3:]
    old, g0 = layer.history(rng, wires, u, rate)
    p = layer.start(net, k, old, g0, params)
    anchor = None
    start = (p, layer3.UNIFORM, np.zeros(2))
    st = {
        n: ((g.reset(p, 35), 0.5) if n in ("raw", "adapter") else start) for n in arms
    }
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = [
        step(st, batch(system, rng, mode, rate))
        for mode in [u] * stable + [v] + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(d.N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = batch(system, rng, m, rate)
        stay = batch(system, other, shift, rate)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    for name in arms:
        for x, y in zip(groups[0][5][name], groups[1][5][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [live.split(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = d.g.o.total(rows)
    total.update(
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = layer3.train(system, D, rng, rate)
        reader = (D, core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([1, 5, 9, 13] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(world.paths(True), cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(
                assess(system, rng, u, v, w, cut, params, rate, False, executor=run)
            )
            same.append(
                assess(system, other, u, v, w, cut, params, rate, True, executor=run)
            )
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(
        *(trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)), strict=True
    )
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
