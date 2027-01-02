"""Compare autonomy-matched calibration with fixed assigned probes on new wirings."""

import copy
import json
from functools import partial

import numpy as np
import torch
from rtm_repair_memodaydory_cloudspoonbill import (
    ARMS as PREVIOUS,
)
from rtm_repair_memodaydory_cloudspoonbill import (
    build,
    c,
    cell,
    core,
    d,
    decode,
    encode,
    fit_weights,
    g,
    layer,
    layer3,
    live,
    model,
    next_odds,
    prior,
    request,
    restart,
    update,
    world,
    z,
)

SEEDS = range(132101001, 132101005)
RATES = (0.025, 0.13, 0.23, 0.32)
ARMS = (*PREVIOUS, "assigned")


def paths():
    return [(23 + i, 23 + (i + 7) % 12, 23 + (i + 11) % 12) for i in range(12)]


def train(system, D, rng, rate, sr):
    par, seq = c.a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    pre = core.setup(net)
    training = []
    held = []
    for i, (old, _, blocks) in enumerate(seq):
        init = layer3.posterior(old, par)
        ctx = c.start(init)
        if i < 18:
            for _, _, _, like in blocks:
                training.append(
                    world.evidence(world.slots(ctx), world.likelihood(like, par))
                )
                ctx = world.commit(ctx, like, par["eps"], ctx[3])
        else:
            held.append(
                (
                    init,
                    [
                        (dev, cue, event, world.ranks(sr, len(cue)))
                        for dev, cue, event, _ in blocks
                    ],
                )
            )
    assert len(held) == 6
    pi = fit_weights(np.array(training))
    trace = encode(pi)

    def calibrate(autonomous):
        grid = []
        for rate0 in (0.02, 0.2, 0.55, 1.0):
            loss = 0.0
            changed = 0
            n = 0
            for init, path in held:
                ctx = (*c.start(init)[:3], trace, 0.0)
                for dev, cue, event, rank in path:
                    parts = world.slots(ctx)
                    obs = g.evidence(net, k, event, cue)
                    weights = world.source(
                        parts, decode(ctx[3]), world.likelihood(obs, par)
                    )
                    tab = live.predict(weights, system[4], cue, par, True)
                    bank = core.Channel(pre, core.prepare(pre, event), tab)
                    proposal = request(bank, dev, event, rank)
                    j = proposal if autonomous else event.j
                    changed += int((proposal != event.j).sum())
                    n += len(j)
                    rec = z.execute(dev, event, j)
                    v = bank.update(rec)
                    truth = g.c.query(dev, dev.task)[0].prod(-1)
                    loss += float(((g.c.take(v, dev.task) - truth) ** 2).sum())
                    like = g.evidence(net, k, rec, cue)
                    zobs = world.evidence(parts, world.likelihood(like, par))
                    carried = next_odds(ctx[3], (zobs, pi, rate0))
                    ctx = world.commit(ctx, like, par["eps"], carried)
            grid.append((loss, rate0, n, changed))
        return min(grid, key=lambda item: (item[0], -item[1]))[1], grid

    a, grid = calibrate(True)
    f, old_grid = calibrate(False)
    assert len({u[2] for u in grid + old_grid}) == 1
    par.update(
        init_weights=pi.tolist(),
        initial=trace.tolist(),
        grid=grid,
        transition=a,
        assigned=f,
        fixed_grid=old_grid,
    )
    return par


def advance(name, ctx, first, like, par, bank):
    if name in ("raw", "adapter"):
        return c.advance(name, ctx, first, like, par)
    if name == "old":
        return prior.advance("memory", ctx, first, like, par["old"], bank)
    rate = par["assigned"] if name == "assigned" else par["transition"]
    if rate == 1.0 and name not in ("table", "full"):
        trace = np.asarray(par["initial"])
        if name == "memory":
            trace = bank.carry(trace, lambda _, init: init)
    else:
        zobs = world.evidence(world.slots(ctx), world.likelihood(like, par))
        obs = zobs, par["init_weights"], rate
        trace = (
            bank.carry(obs, next_odds) if name == "memory" else next_odds(ctx[3], obs)
        )
    return world.commit(ctx, like, par["eps"], trace)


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
        if name in ("external", "full", "table") or (
            name == "assigned" and params["assigned"] == params["transition"]
        ):
            assert np.array_equal(j, actlog["memory"])
            assert np.array_equal(
                g.c.take(out[name], dev.task) >= 0,
                g.c.take(out["memory"], dev.task) >= 0,
            )
            err = max(err, float(abs(out[name] - out["memory"]).max()))
        st[name] = advance(name, ctx, first, like, params, bank)
    assert err < 1e-10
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
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.43, 0.76, 0.97], len(event.i)))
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
    start = restart(p, params)
    st = {
        n: (
            (g.reset(p, 35), 0.5)
            if n in ("raw", "adapter")
            else c.start(p)
            if n == "old"
            else start
        )
        for n in arms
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
        params = train(
            system,
            D,
            np.random.default_rng(seed + 30000),
            rate,
            np.random.default_rng(seed + 20000),
        )
        params["old"] = prior.train(
            system, D, np.random.default_rng(seed + 30000), rate
        )
        assert params["old"]["eps"] == params["eps"]
        sr = np.random.default_rng(seed + 10000)
        reader = (D, core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([0, 16] * 6)
        picked = []
        same = []
        for (u, v, w), cut in zip(paths(), cuts, strict=True):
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
