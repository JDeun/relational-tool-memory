"""Read a common relation at the tool branch and retain the short evidence."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_opalibis as fit
import torch

world, c = fit.a, fit.c
layer3, model, core = world.t, c.m.model, world.core
d, cell, g, b, z, layer, live = c.m.d, c.m.cell, c.g, c.m.b, c.z, c.m.layer, world.live
update = c.m.update
SEEDS = range(128101001, 128101005)
RATES = (0.045, 0.135, 0.215, 0.305)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "old",
    "reset",
    "flat",
    "local",
    "mean",
    "forget",
    "swap",
    "remove",
    "reverse",
    "output",
)


def build(name, system, par, pre, view, ctx, cue, first, row, s, q):
    if name in ("raw", "adapter"):
        return c.build(name, system, par, pre, view, ctx, cue, first, row, s, q)
    if name == "old":
        return world.prev.build(
            "external", system, par["old"], pre, view, ctx, cue, first, row, s, q
        )
    p, y = world.prior(ctx, row, par, name, (s, q) if name == "memory" else None)
    if name == "flat":
        p = c.EMPTY
    if name == "remove":
        p = layer3.UNIFORM
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    ev = world.likelihood(first, par)
    if name == "local":
        weights = np.broadcast_to(p, ev.shape)
    elif name == "table":
        weights = world.full(p, ev)
    else:
        weights = world.shared(p, ev)
    if name == "table":
        tab = model.data.task.table(None, system[5], weights, cue, par)
    else:
        tab = live.predict(weights, system[4], cue, par, True)
    if name == "memory":
        bank = c.m.basecase.State(pre, view, y)
        bank.install(tab)
    else:
        bank = core.Channel(pre, view, tab)
    return tab, bank


def advance(name, ctx, first, like, par):
    if name in ("raw", "adapter"):
        return c.advance(name, ctx, first, like, par)
    if name == "old":
        return c.advance("external", ctx, first, like, par["old"])
    return world.advance(ctx, first, like, par, name != "reset")


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    net, _rho, k = system[3:6]
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _, pre = reader
    rank = anchor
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
            j = world.prev.world.best(
                world.prev.world.tied(event, cell.score(net, post, dev, event)), rank
            )
        else:
            j = world.prev.world.best(
                world.prev.world.tied(event, bank.score(dev.task, event)), rank
            )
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
        if name in ("external", "full", "table") and np.array_equal(
            j, actlog["memory"]
        ):
            err = max(err, float(abs(out[name] - out["memory"]).max()))
        st[name] = advance(name, ctx, first, like, params)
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
    sr,
    arms=ARMS,
    primary="memory",
    executor=block,
):
    net, _, k, wires = system[3:]
    old, g0 = layer.history(rng, wires, u, rate)
    p = layer.start(net, k, old, g0, params)
    anchor = None
    start = c.start(p)
    st = {
        n: ((g.reset(p, 35), 0.5) if n in ("raw", "adapter") else start) for n in arms
    }
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = []
    for mode in [u] * stable + [v] + [shift] * duration:
        anchor = world.ranks(sr)
        prefix.append(step(st, batch(system, rng, mode, rate)))
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(d.N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        anchor = world.ranks(sr)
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
        params = fit.train(system, D, np.random.default_rng(seed + 30000), rate)
        params["old"] = c.train(system, D, np.random.default_rng(seed + 30000), rate)
        assert params["old"]["eps"] == params["eps"]
        sr = np.random.default_rng(seed + 10000)
        reader = (D, core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([0, 16] * 6)
        picked = []
        same = []
        for (u, v, w), cut in zip(world.paths(), cuts, strict=True):
            other = copy.deepcopy(rng)
            sr2 = copy.deepcopy(sr)
            picked.append(
                assess(system, rng, u, v, w, cut, params, rate, False, sr, executor=run)
            )
            same.append(
                assess(
                    system, other, u, v, w, cut, params, rate, True, sr2, executor=run
                )
            )
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(*(trial(s, r) for s, r in zip(seeds, RATES, strict=True)), strict=True)
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
