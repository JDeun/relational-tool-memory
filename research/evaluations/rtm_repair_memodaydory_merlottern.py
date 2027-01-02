"""Select the trust temperature on fixed training encounters and freeze it for deployment tests."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_rubypewee as run
import torch

g, z, c, t, a, world, core, live, d, fit = (
    run.g,
    run.z,
    run.c,
    run.layer3,
    run.world,
    run.world,
    run.core,
    run.live,
    run.d,
    run.fit,
)
model, cell, update, advance, batch = (
    run.model,
    run.cell,
    run.update,
    run.advance,
    run.batch,
)
SEEDS = range(130101001, 130101005)
RATES = (0.04, 0.12, 0.20, 0.30)
ARMS = (
    "memory",
    "external",
    "likelihood",
    "temp0",
    "temp1",
    "temp4",
    "temp16",
    "temp64",
    "forget",
    "raw",
    "adapter",
)


def select(stats, j):
    return max(stats, key=lambda v: (v[j], -v[0]))[0]


def train(system, D, rng, rate):
    par, seq = c.a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    samples = []
    for i, (old, _, blocks) in enumerate(seq):
        state = c.start(t.posterior(old, par))
        for dev, cue, event, like in blocks:
            first = g.evidence(net, k, event, cue)
            g0 = a.gain(state, first, like, par)
            samples.append(
                (
                    i,
                    state,
                    g0,
                    a.likelihood(first, par),
                    a.likelihood(like, par),
                    dev,
                    cue,
                    event,
                    z.execute(dev, event, event.j) if i >= 18 else None,
                )
            )
            state, _ = c.step(state, like, g0, par["eps"], np.inf)
    t0, target = map(
        np.array,
        zip(*[(s[3], inc) for i, s, inc, *_ in samples if i < 18], strict=True),
    )
    loc = t0.mean(0)
    sd = t0.std(0).clip(min=1.0e-6)
    design = np.column_stack((np.ones(len(t0)), (t0 - loc) / sd))
    coef = np.linalg.solve(
        design.T @ design + np.diag([0.0, 8.0, 8.0, 8.0]), design.T @ target
    )
    par.update(loc=loc.tolist(), sd=sd.tolist(), ridge=coef.tolist(), reset=0.12)
    values = []
    pre = core.setup(net)
    for beta in (1.0, 4.0, 16.0, 64.0):
        par.update(beta=beta)
        val = 0.0
        count = 0
        for i, state, _, L, B, dev, cue, ev, rec in samples:
            if i < 18:
                continue
            p = fit.prior(state, par)
            tab = live.predict(a.mixed(p, L), system[4], cue, par, True)
            bank = core.Channel(pre, core.prepare(pre, ev), tab)
            assert np.array_equal(B, a.likelihood(g.evidence(net, k, rec, cue), par))
            truth, side, seen = g.c.query(dev, dev.task)
            pred = g.c.infer(g.c.take(bank.update(rec).round(12), dev.task), side, seen)
            count += int((truth == pred).all(-1).sum())
            val += np.log(a.joint(p, B) / a.joint(p, L))
        values.append((beta, count, val))
    par.update(beta=select(values, 1), alt=select(values, 2), grid=values)
    return par


def build(name, system, par, *args):
    if name == "likelihood":
        par = dict(par, beta=par["alt"])
    if name.startswith("temp"):
        par = dict(par, beta=float(name[4:]))
    return run.build(name, system, par, *args)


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
    old, g0 = run.layer.history(rng, wires, u, rate)
    p = run.layer.start(net, k, old, g0, params)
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
        params = train(system, D, np.random.default_rng(seed + 30000), rate)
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
