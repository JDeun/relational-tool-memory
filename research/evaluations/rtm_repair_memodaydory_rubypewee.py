"""Route a learned state through the tool heads before selecting a real response."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_silverwaxbill as fit
import rtm_repair_memodaydory_violetauk as prev
import torch

world, c = fit.a, fit.c
layer3, model, core = world.t, c.m.model, world.core
d, cell, g, b, z, layer, live = c.m.d, c.m.cell, c.g, c.m.b, c.z, c.m.layer, world.live
update = c.m.update
SEEDS = range(129301001, 129301005)
RATES = (0.025, 0.115, 0.225, 0.315)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "old",
    "reset",
    "pulse",
    "flat",
    "local",
    "all",
    "weak",
    "negative",
    "forget",
    "swap",
    "remove",
    "reverse",
    "output",
)


def clear(ctx):
    return ctx[0], ctx[1], c.EMPTY, np.r_[ctx[3][:2], 0.0], 0.0


def build(name, system, par, pre, view, ctx, cue, first, row, s, q):
    if name in ("raw", "adapter"):
        return c.build(name, system, par, pre, view, ctx, cue, first, row, s, q)
    if name == "old":
        return prev.build(
            "external", system, par["old"], pre, view, ctx, cue, first, row, s, q
        )
    if name == "memory":
        hidden = np.zeros((len(first), 4, 2))
        hidden[:, :3, 0] = ctx[3]
        bank = c.m.basecase.State(pre, view, hidden)
        trace = bank.s[0, :3, 0, 0]
        bank.s[:, :, 0, 1] = fit.logits(trace, par)
        p = fit.soft(bank.s[0, :, 0, 1]) @ world.base.tile(ctx)
    else:
        p = fit.prior(ctx, par, name)
    if name == "flat":
        p = c.EMPTY
    if name == "remove":
        p = layer3.UNIFORM
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    ev = world.likelihood(first, par)
    if name == "local":
        weights = np.broadcast_to(p, ev.shape)
    elif name == "all":
        weights = world.base.shared(p, ev)
    elif name == "table":
        weights = core.norm(world.slow(p, ev))
    else:
        weights = world.mixed(p, ev)
    if name == "table":
        tab = model.data.task.table(None, system[5], weights, cue, par)
    else:
        tab = live.predict(weights, system[4], cue, par, True)
    if name == "memory":
        bank.install(tab)
    else:
        bank = core.Channel(pre, view, tab)
    return tab, bank


def advance(name, ctx, first, like, par):
    if name in ("raw", "adapter"):
        return c.advance(name, ctx, first, like, par)
    if name == "old":
        return world.base.advance(ctx, first, like, par["old"], True)
    return world.advance(ctx, first, like, par, name != "reset")


def diagnose(
    ctx, par, pre, view, system, cue, first, row, s, q, bank, dev, event, rec, rank
):
    acc = ctx[3]
    high = bank.s[0, :, 0, 1].copy()
    low = fit.logits(acc, par, "forget")
    effect = np.r_[0.0, (acc / par["sd"]) @ np.asarray(par["ridge"])[1:]] * par["beta"]
    assert abs(high - low - effect).max() < 1.0e-10
    p = fit.soft(high) @ world.base.tile(ctx)
    r = fit.soft(low) @ world.base.tile(ctx)
    _, blank = build("forget", system, par, pre, view, ctx, cue, first, row, s, q)
    u = bank.score(dev.task, event)
    v = blank.score(dev.task, event)

    def best(x):
        return world.prev.world.best(world.prev.world.tied(event, x), rank)

    scores = np.sort(np.where(np.arange(8) // 2 != event.i[:, None] // 2, u, -np.inf))
    gap = scores[:, -1] - scores[:, -2]
    mass = abs(bank.read() - blank.read()).max(1)
    ref = g.c.take(blank.update(rec), dev.task)
    return [
        float(abs(val).max())
        for val in (acc, effect, fit.soft(high) - fit.soft(low), p - r, mass, u - v)
    ] + [
        float(gap.mean()),
        int((gap < 1.0e-10).sum()),
        int((best(u) != best(v)).sum()),
    ], ref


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
            audit, ref = diagnose(
                ctx,
                params,
                pre,
                view,
                system,
                cue,
                first,
                row,
                s,
                q,
                bank,
                dev,
                event,
                rec,
                rank,
            )
        if name == "full":
            val = cell.answer(net, cell.direct(cell.posterior(net, rec), tab))
        else:
            val = update(name, bank, rec)
        out[name] = val.round(12)
        if name == "memory":
            ans = g.c.take(val, dev.task)
            audit.extend(
                [
                    float(abs(ans - ref).max()),
                    float(abs(ans).mean()),
                    int(((ans.round(12) >= 0) != (ref.round(12) >= 0)).sum()),
                ]
            )
        if name in ("external", "full", "table") and np.array_equal(
            j, actlog["memory"]
        ):
            err = max(err, float(abs(out[name] - out["memory"]).max()))
        st[name] = advance(name, ctx, first, like, params)
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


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
    stable, duration = 2, 2

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = []
    for mode in [u] * stable + [v] + [shift] * duration:
        anchor = world.ranks(sr)
        prefix.append(step(st, batch(system, rng, mode, rate)))
        if len(prefix) == 3:
            st["pulse"] = clear(st["pulse"])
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

    def phases(r):
        return [
            r[0]["scores"][k][2] for k in ("memory", "pulse", "reset", "forget", "weak")
        ] + [int((r[3]["pulse"] != r[3]["memory"]).sum())]

    total.update(
        phase=[phases(r) for r in prefix + groups],
        audit=[r[7] for r in prefix + groups],
    )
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
        params["old"] = prev.fit.train(
            system, D, np.random.default_rng(seed + 30000), rate
        )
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
