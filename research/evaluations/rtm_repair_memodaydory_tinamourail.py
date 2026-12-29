"""Marginalize common causes through one predictive prior and one matched update."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_alpineprinia as previous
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
    split,
    train,
    update,
    world,
    z,
)

SEEDS = range(140501001, 140501005)
RATES = (0.045, 0.115, 0.215, 0.285)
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
    "mixed",
    "nullprior",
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
    "always",
    "past",
    "legacygate",
    "slot",
    "soft",
    "ratio",
    "reversegate",
    "ee",
)


def prior_mass(parts, w, null=False):
    p = split.h.pack(parts)
    weights = w[1:].copy()
    if len(p) == 2:
        weights[1] += weights[2]
    prior = weights[: len(p)] @ p
    if null:
        prior[22] += w[0]
    else:
        prior += w[0] / p.shape[1]
    return prior


def joint(parts, w, x, null=False, channel=None):
    prior = prior_mass(parts, w, null)
    y = previous.previous.excluded_product(x)
    y *= prior
    mass = y.sum(1)
    if np.any(mass <= 0.0):
        raise ValueError("impossible shared evidence")
    if channel is not None:
        channel[:] = mass
        mass = channel
    return y / mass[:, None], mass


def literal(parts, w, x, null=False):
    results = []
    mass = []
    for i in range(len(x)):
        a = np.delete(x, i, axis=0).prod(0)
        v = sum(w[k] * (a * parts[k]) for k in (1, 2, 3))
        if null:
            v[22] += w[0] * a[22]
        else:
            v += w[0] * a / len(a)
        n = v.sum()
        if n <= 0.0:
            raise ValueError("impossible shared evidence")
        results.append(v / n)
        mass.append(n)
    return np.stack(results), np.array(mass)


def proof(parts, x, null=False):
    full = x.prod(0)
    p = split.h.pack(parts)
    z = np.empty(4)
    z[0] = full[22] if null else full.mean()
    z[1 : len(p) + 1] = p @ full
    if len(p) == 2:
        z[3] = z[2]
    if not z.any():
        raise ValueError("empty joint evidence")
    return z


def reference(parts, x, null=False):
    a = np.prod(x, 0)
    return np.array([a[22] if null else a.mean(), *[np.sum(a * v) for v in parts[1:]]])


def matches(params, name):
    return name in ("table", "full", "external")


def build(name, system, par, pre, view, ctx, cue, first, row, s, q, draw=None):
    if name in EXISTING:
        return previous.build(
            "external" if name == "ratio" else name,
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
    if name == "table":
        vals, mass = literal(parts, w, x)
        tab = model.data.task.table(None, system[5], vals, cue, par)
    else:
        channel = bank.s[:, 3, 0, 0] if name == "memory" else None
        vals, mass = joint(parts, w, x, name == "nullprior", channel)
        tab = live.predict(vals, system[4], cue, par, True)
    if name == "memory":
        bank.install(tab)
    else:
        bank = core.Channel(pre, view, tab)
    bank.branch = "cc"
    bank.evidence = mass
    return tab, bank


def advance(name, ctx, first, like, par, bank, index):
    if name in EXISTING or name == "mixed":
        return previous.advance(
            "external" if name in ("mixed", "ratio") else name,
            ctx,
            first,
            like,
            par,
            bank,
            index,
        )
    method = reference if name == "table" else proof
    zz = method(world.slots(ctx), world.likelihood(like, par), name == "nullprior")
    obs = zz, par["init_weights"], 0.2, None, "plain"
    trace = (
        bank.carry(obs, base.next_odds)
        if name == "memory"
        else base.next_odds(ctx[3], obs)
    )
    return world.commit(ctx, like, par["eps"], trace)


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
            ratio = bank.evidence.copy()
            np.testing.assert_array_equal(bank.s[:, 3, 0, 0], ratio)
            fresh = previous.previous.excluded_product(
                world.likelihood(first, params)
            ).mean(1)
            remembered = np.round(1.0 - decode(ctx[3])[0] * fresh / ratio, 12)
            assert (remembered >= 0.0).all() and (remembered <= 1.0).all()
            counts = [int((remembered > t).sum()) for t in (0.5, 0.75, 0.25)]
        if matches(params, name):
            np.testing.assert_allclose(bank.evidence, ratio, atol=0.0, rtol=1.0e-11)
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
    assert 0 <= counts[1] <= counts[0] <= counts[2] <= len(miss)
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
    event = event._replace(due=event.due * rng.choice([0.48, 0.74, 0.89], len(event.i)))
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
            [(23 + i, 23 + (i + 3) % 12, 23 + (i + 10) % 12) for i in range(12)],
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
