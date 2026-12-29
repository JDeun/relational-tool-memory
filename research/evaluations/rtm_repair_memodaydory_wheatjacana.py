"""Learn the usefulness of a prior from paired training-only tool interventions."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_tinamourail as common
import rtm_repair_memodaydory_wheatrobin as fit
import torch
from rtm_repair_memodaydory_bronzerail import (
    base,
    cell,
    core,
    d,
    decode,
    g,
    layer,
    layer3,
    live,
    model,
    prior,
    request,
    restart,
    schedule,
    update,
    world,
    z,
)

SEEDS = range(140901001, 140901005)
RATES = (0.05, 0.135, 0.205, 0.275)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "old",
    "matched",
    "quarter",
    "long",
    "ee",
    "hh",
    "random",
    "always",
    "soft",
    "past",
    "legacygate",
    "slot",
    "reversegate",
    "ratio",
    "joint",
    "pooled",
    "winner",
    "flipped",
    "reset",
    "forget",
    "negative",
    "remove",
    "reverse",
    "output",
)
EXISTING = (
    "raw",
    "adapter",
    "old",
    "matched",
    "quarter",
    "long",
    "hh",
    "random",
    "remove",
    "legacygate",
    "slot",
    "ee",
    "joint",
)


def data(parts, w, x):
    p = common.previous.common_prior(parts, w)
    a = common.previous.previous.excluded_product(x)
    total = a.sum(1)
    if (total <= 0.0).any():
        raise ValueError("impossible common evidence")
    ratio = np.round(x.shape[1] * (a @ p) / total, 12)
    peak = np.round(a.max(1) / total, 12)
    region = 2 * (ratio > 1.0).astype(int) + (peak > 0.5).astype(int)
    return a, p, region


def decide(values, rule, channel=None):
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    alpha = levels * 0.5
    if channel is not None:
        channel[:] = alpha
        alpha = channel
    mix = alpha[:, None]
    factors = (1.0 - mix) / len(p) + mix * p
    y = a * factors
    mass = y.sum(1, keepdims=True)
    no_support = mass[:, 0] <= 0.0
    if no_support.any():
        y[no_support] = a[no_support]
        mass[no_support] = y[no_support].sum(1, keepdims=True)
    return y / mass, region, levels


def literal(parts, w, x, rule):
    n = x.shape[1]
    p0 = np.full(n, 1.0 / n)
    s = w[1:].sum()
    p = sum(w[k] * parts[k] for k in (1, 2, 3)) / s if s > 0.0 else p0
    out = []
    zones = []
    chosen = []
    for i in range(len(x)):
        a = np.delete(x, i, 0).prod(0)
        if not a.sum():
            raise ValueError("impossible common evidence")
        f = a / a.sum()
        z = 2 * int(np.round((a * p).sum() / (a * p0).sum(), 12) > 1) + int(
            np.round(f.max(), 12) > 0.5
        )
        j = rule[z]
        t = (2 - j) * a * p0 + j * a * p
        if not t.sum():
            t = a
        out.append(t / t.sum())
        zones.append(z)
        chosen.append(j)
    return np.stack(out), np.asarray(zones), np.asarray(chosen)


def learn_region(v):
    assert v.ndim == 2 and v.shape[1] == 3
    k = int(v.sum(0).argmax())
    diff = v[:, k, None] - v
    total = diff.sum(0)
    limit = np.sqrt(len(v)) * diff.std(0, ddof=1) if len(v) > 1 else np.zeros(3)
    accepted = np.flatnonzero(total <= limit + 1.0e-10)
    return {
        "choice": int(accepted[0]),
        "winner": k,
        "hit": v.sum(0).tolist(),
        "deficit": total.tolist(),
        "limit": limit.tolist(),
    }


def learn_switch(system, par, seed, rate):
    net, rho, k, wires = system[3:]
    rng = np.random.default_rng(seed + 20000)
    sr = np.random.default_rng(seed + 60000)
    pre = common.core.setup(net)
    rows = np.zeros((24, 4, 3), dtype=int)
    sizes = np.zeros((24, 4), dtype=int)
    counts = []
    for i in range(24):
        u = (5 * i + 4) % 22
        v = (u + 8) % 22
        h = (u + 15) % 22
        old, notes = common.layer.history(rng, wires, u, rate)
        ctx = common.restart(common.layer.start(net, k, old, notes, par), par)
        for mode in (u, v, h, u if i % 2 else h):
            dev, cue, event, rank = fit.soft_sample(rng, sr, system, mode, rate)
            x = common.world.likelihood(common.g.evidence(net, k, event, cue), par)
            values = data(common.world.slots(ctx), common.decode(ctx[3]), x)
            view = common.core.prepare(pre, event)
            banks = []
            for j in (0, 1, 2):
                vals, region, _ = decide(values, [j] * 4)
                tab = common.live.predict(vals, rho, cue, par, True)
                banks.append(common.core.Channel(pre, view, tab))
            requests = [common.request(bank, dev, event, rank) for bank in banks]
            records = {}
            for q in requests:
                if q.tobytes() not in records:
                    records[q.tobytes()] = common.z.execute(dev, event, q)
            counts.append(fit.fit.count(requests))
            assert len(records) == counts[-1][1]
            truth, side, seen = common.g.c.query(dev, dev.task)
            sizes[i] += np.bincount(region, minlength=4)
            for j, (q, bank) in enumerate(zip(requests, banks, strict=True)):
                rec = records[q.tobytes()]
                val = bank.update(rec).round(12)
                pred = common.g.c.infer(common.g.c.take(val, dev.task), side, seen)
                hit = (pred == truth).all(-1).sum(1)
                np.add.at(rows[i, :, j], region, hit)
            like = common.g.evidence(net, k, records[requests[1].tobytes()], cue)
            ctx = common.advance("external", ctx, None, like, par, banks[1], 0)
    assert sizes.sum() == 1536 and (rows <= 4 * sizes[:, :, None]).all()
    local = [learn_region(rows[:, j]) for j in range(4)]
    pooled = learn_region(rows.sum(1))
    return {
        "groups": local,
        "pooled": pooled,
        "rule": [r["choice"] for r in local],
        "devices": sizes.tolist(),
        "paired": rows.tolist(),
        "counts": counts,
    }


def train(system, D, seed, rate):
    par = fit.train_routes(system, D, seed, rate)
    par["switch"] = learn_switch(system, par, seed, rate)
    return par


def rule_for(par, name):
    r = par["switch"]
    if name == "always":
        return [0] * 4
    if name == "soft":
        return [1] * 4
    if name == "past":
        return [2] * 4
    if name == "ratio":
        return [0, 0, 2, 2]
    if name == "reversegate":
        return [2, 2, 0, 0]
    if name == "pooled":
        return [r["pooled"]["choice"]] * 4
    if name == "winner":
        return [g["winner"] for g in r["groups"]]
    if name == "flipped":
        return r["rule"][::-1]
    return r["rule"]


def matches(params, name):
    return name in ("table", "full", "external")


def build(name, system, par, pre, view, ctx, cue, first, row, s, q, draw=None):
    if name in EXISTING:
        return common.build(
            "external" if name == "joint" else name,
            system,
            par,
            pre,
            view,
            ctx,
            cue,
            first,
            row,
            s,
            q,
            draw,
        )
    parts = world.slots(ctx)
    x = world.likelihood(first, par)
    if name == "memory":
        bank = base.mem.Recurrent(pre, view, ctx[3])
        w = decode(bank.trace)
    else:
        w = decode(-ctx[3] if name == "negative" else ctx[3])
        if name == "forget":
            w = np.full(4, 0.25)
        if name == "reset":
            w = np.asarray(par["init_weights"])
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    rule = rule_for(par, name)
    if name == "table":
        vals, region, levels = literal(parts, w, x, rule)
        tab = model.data.task.table(None, system[5], vals, cue, par)
    else:
        channel = bank.s[:, 3, 0, 0] if name == "memory" else None
        vals, region, levels = decide(data(parts, w, x), rule, channel)
        tab = live.predict(vals, system[4], cue, par, True)
    if name == "memory":
        bank.install(tab)
    else:
        bank = core.Channel(pre, view, tab)
    bank.branch = "rr"
    bank.region, bank.levels = region, levels
    return tab, bank


def advance(name, ctx, first, like, par, bank, index):
    method = (
        name
        if name in ("memory", "table") or (name in EXISTING and name != "joint")
        else "external"
    )
    return common.advance(method, ctx, first, like, par, bank, index)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    net, _rho, k = system[3:6]
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _, pre, coin = reader
    index, draw = next(coin)
    coin_draw = float(draw)
    rank = anchor
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    records, out, actlog = {}, {}, {}
    err = 0.0
    counts = []
    for name in arms:
        ctx = st[name]
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank = build(
            name, system, params, pre, view, ctx, cue, first, row, s, q, coin_draw
        )
        if name == "memory":
            ratio = bank.levels.copy()
            area = bank.region.copy()
            np.testing.assert_array_equal(bank.s[:, 3, 0, 0], 0.5 * ratio)
            counts = np.bincount(ratio, minlength=3).tolist()
        if matches(params, name):
            np.testing.assert_array_equal(bank.levels, ratio)
            np.testing.assert_array_equal(bank.region, area)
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
        if matches(params, name):
            assert np.array_equal(j, actlog["memory"])
            assert np.array_equal(
                g.c.take(out[name], dev.task) >= 0,
                g.c.take(out["memory"], dev.task) >= 0,
            )
            err = max(err, float(abs(out[name] - out["memory"]).max()))
        st[name] = advance(name, ctx, first, like, params, bank, index)
        if name == "memory":
            assert np.array_equal(bank.trace, st[name][3])
        if matches(params, name):
            assert abs(st[name][3] - st["memory"][3]).max() < 1.0e-10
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
    assert sum(counts) == len(miss)
    changed = actlog["ee"] != actlog["memory"]
    different = (g.c.take(out["memory"], dev.task) >= 0) != (
        g.c.take(out["ee"], dev.task) >= 0
    )
    audit.extend(
        [
            index,
            *counts,
            int(changed.sum()),
            int(different.sum()),
            int((different & ~changed[:, None]).sum()),
        ]
    )
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.42, 0.72, 0.95], len(event.i)))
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
            else prior.restart(p, params["old"])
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
        if len(groups) == 2 and cut == d.N:
            assert np.array_equal(states[0]["random"][3], states[1]["random"][3])
    for name in arms:
        for x, y in zip(groups[0][5][name], groups[1][5][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [live.split(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = d.g.o.total(rows)

    pos = 0 if cut == 0 else 2
    audit = np.array([groups[pos][7], groups[pos + 1][7]]).sum(0).tolist()
    total.update(
        changes=audit,
        stages=[
            {
                name: [
                    int(ok[:, :, 0].sum()),
                    int(ok[:, :, 1].sum()),
                    int(ok.all(-1).sum()),
                ]
                for name, ok in t[1].items()
            }
            for t in prefix
        ],
        actions=[
            {name: int((j != t[3][primary]).sum()) for name, j in t[3].items()}
            for t in prefix
        ],
        prefix_events=[a[7][8:] for a in prefix],
        timeline=[a[7][8:] for a in prefix + groups],
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = train(system, D, seed, rate)
        params["old"] = prior.train(
            system, D, np.random.default_rng(seed + 30000), rate
        )
        assert params["old"]["eps"] == params["eps"]
        sr = np.random.default_rng(seed + 10000)
        reader = (D, core.setup(system[3]))
        coin = np.random.default_rng(seed + 70000)
        cuts = rng.permutation([0, 16] * 6)
        picked = []
        same = []
        for (u, v, w), cut in zip(
            [(23 + i, 23 + (i + 4) % 12, 23 + (i + 11) % 12) for i in range(12)],
            cuts,
            strict=True,
        ):
            other = copy.deepcopy(rng)
            sr2 = copy.deepcopy(sr)
            plan = list(zip([0, 1, 2, 3, 4, 5, 5, 6, 6], schedule(coin), strict=True))
            left, right = iter(plan), iter(plan)
            run = partial(block, reader=(*reader, left))
            paired = partial(block, reader=(*reader, right))
            picked.append(
                assess(system, rng, u, v, w, cut, params, rate, False, sr, executor=run)
            )
            same.append(
                assess(
                    system,
                    other,
                    u,
                    v,
                    w,
                    cut,
                    params,
                    rate,
                    True,
                    sr2,
                    executor=paired,
                )
            )
            assert rng.bit_generator.state == other.bit_generator.state
            assert next(left, None) is None and next(right, None) is None
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(*(trial(s, r) for s, r in zip(seeds, RATES, strict=True)), strict=True)
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
