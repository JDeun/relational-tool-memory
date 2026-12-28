"""Use recurrent reliability only after corroborating or conflicting observations."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_jasperauk as mem
import rtm_repair_memodaydory_rubypewee as prev
import torch
from rtm_repair_memodaydory_rubypewee import (
    c,
    cell,
    core,
    d,
    fit,
    g,
    layer,
    layer3,
    live,
    model,
    z,
)

world = mem.world
SEEDS = range(130701001, 130701005)
RATES = (0.04, 0.115, 0.20, 0.285)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "old",
    "always",
    "latest",
    "forget",
    "force",
    "negative",
    "remove",
    "reverse",
    "output",
)


def policy(trace, inc):
    if inc is None:
        return trace.copy()
    keep = np.where((trace > 0) & (inc < -0.04), 0.0, 0.6)
    return np.where(abs(inc) > 0.04, trace * keep + inc, trace)


def train(system, D, rng, rate):
    par, seq = c.a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    pairs = []
    held = []
    for i, (old, _, blocks) in enumerate(seq):
        state = c.start(layer3.posterior(old, par))
        for dev, cue, event, like in blocks:
            first = g.evidence(net, k, event, cue)
            inc = world.gain(state, first, like, par)
            if i < 18:
                pairs.append((state[3], inc))
            else:
                rec = z.execute(dev, event, event.j)
                assert np.array_equal(g.evidence(net, k, rec, cue), like)
                held.append((state, dev, cue, event, first, rec))
            state = mem.commit(state, like, par["eps"], policy(state[3], inc))
    traces, target = map(np.array, zip(*pairs, strict=True))
    loc = traces.mean(0)
    sd = traces.std(0).clip(min=1.0e-6)
    A = np.column_stack((np.ones(len(traces)), (traces - loc) / sd))
    ridge = np.linalg.solve(A.T @ A + np.diag([0.0, 8.0, 8.0, 8.0]), A.T @ target)
    par.update(loc=loc.tolist(), sd=sd.tolist(), ridge=ridge.tolist(), beta=4.0)
    pre = core.setup(net)
    grid = []
    for fac in (0.0, 0.25, 0.5, 1.0):
        cost = 0.0
        for state, dev, cue, event, first, rec in held:
            p = fit.prior(state, par, trace=state[3] * fac)
            weights = world.mixed(p, world.likelihood(first, par))
            tab = live.predict(weights, system[4], cue, par, True)
            val = core.Channel(pre, core.prepare(pre, event), tab).update(rec)
            truth = g.c.query(dev, dev.task)[0].prod(-1)
            cost += float(np.square(g.c.take(val, dev.task) - truth).sum())
        grid.append((cost, fac))
    par.update(factor=min(grid)[1], grid=grid)
    return par


def build(name, system, par, pre, view, ctx, cue, first, row, s, q):
    if name in ("raw", "adapter"):
        return prev.build(name, system, par, pre, view, ctx, cue, first, row, s, q)
    if name == "old":
        return prev.build(
            "memory", system, par["old"], pre, view, ctx, cue, first, row, s, q
        )
    bank = mem.Recurrent(pre, view, ctx[3]) if name == "memory" else None
    trace = ctx[3] if bank is None else bank.trace
    fac = 1.0 if name == "force" else par["factor"]
    p = fit.prior(ctx, par, name, trace * fac)
    if name == "remove":
        p = layer3.UNIFORM
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    L = world.likelihood(first, par)
    if name == "table":
        weights = core.norm(world.ref.slow(p, L))
        tab = model.data.task.table(None, system[5], weights, cue, par)
    else:
        tab = live.predict(world.mixed(p, L), system[4], cue, par, True)
    if bank is None:
        bank = core.Channel(pre, view, tab)
    else:
        bank.install(tab)
    return tab, bank


def update(name, bank, rec):
    return prev.update("memory", bank, rec) if name == "old" else bank.update(rec)


def advance(name, ctx, first, like, par, bank):
    if name in ("raw", "adapter"):
        return c.advance(name, ctx, first, like, par)
    if name == "old":
        return world.ref.advance(ctx, first, like, par["old"])
    inc = world.gain(ctx, first, like, par)
    if name == "memory":
        trace = bank.carry(inc, policy)
    elif name == "always":
        trace = mem.decay(ctx[3], inc)
    elif name == "latest":
        trace = inc
    else:
        trace = policy(ctx[3], inc)
    return mem.commit(ctx, like, par["eps"], trace)


def request(bank, dev, event, rank):
    return world.prev.world.best(
        world.prev.world.tied(event, bank.score(dev.task, event)), rank
    )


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
        if name == "memory":
            _, blank = build(
                "forget", system, params, pre, view, ctx, cue, first, row, s, q
            )
            candidate = request(blank, dev, event, rank)
            other = event.j if fixed else candidate
            saved = ctx
            before = bank.read().copy()
            alt_prior = blank.read().copy()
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
        st[name] = advance(name, ctx, first, like, params, bank)
    observed = records.get(other.tobytes())
    rec = observed[0] if observed is not None else z.execute(dev, event, other)
    truth, side, reading = g.c.query(dev, dev.task)

    def good(vals):
        return (
            g.c.infer(g.c.take(vals.round(12), dev.task), side, reading) == truth
        ).all(-1)

    mine = good(out["memory"])
    alt = good(blank.update(rec))
    diff = other != actlog["memory"]
    equal = (before == alt_prior).all(1)
    audit = [
        int(x.sum())
        for mask in (diff, ~diff)
        for x in (mask, mask[:, None] & mine & ~alt, mask[:, None] & alt & ~mine)
    ]
    audit.extend([int(equal.sum()), int((saved[3] != st["memory"][3]).sum())])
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

    pos = 0 if cut == 0 else 2
    audit = np.array([groups[pos][7], groups[pos + 1][7]]).sum(0).tolist()
    total.update(
        changes=audit,
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = train(system, D, np.random.default_rng(seed + 30000), rate)
        params["old"] = fit.train(system, D, np.random.default_rng(seed + 30000), rate)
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
