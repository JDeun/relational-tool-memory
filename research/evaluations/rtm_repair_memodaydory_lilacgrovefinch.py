"""Preserve the direction of a source adjustment only if calibration supports it."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_bronzechukar as anchor
import rtm_repair_memodaydory_tinamourail as common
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
from rtm_repair_memodaydory_wheatjacana import data, decide, literal

SEEDS = range(147901001, 147901005)
RATES = (0.065, 0.125, 0.255, 0.285)
ARMS = (
    "memory",
    "external",
    "table",
    "full",
    "raw",
    "adapter",
    "old",
    "ee",
    "random",
    "always",
    "soft",
    "past",
    "joint",
    "prior_both",
    "paired_heads",
    "unfiltered",
    "power0",
    "powerhalf",
    "power1",
    "source_read",
    "source_act",
    "cv",
    "hit_power",
    "prob_power",
    "src0",
    "srcpartial",
    "src1",
    "hit_source",
    "limited",
    "limitedhalf",
    "limited1",
    "hit_limited",
    "flat",
    "roll",
    "opposite",
    "flat_fit",
    "flipped",
    "reset",
    "forget",
    "negative",
    "remove",
    "reverse",
    "output",
    "former",
    "guarded",
    "positive",
    "center",
    "rank",
    "free",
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


import rtm_repair_memodaydory_meadowcoastpipit as original
from rtm_repair_memodaydory_meadowcoastpipit import (
    dissonance,
    explicit_power,
    independent_source,
    matches,
    original_source,
    policies,
    power_pair,
    symmetric,
    tempered,
)
from rtm_repair_memodaydory_meadowcoastpipit import (
    source_pair as original_pair,
)


def source_pair(par, name):
    if name == "free":
        return par["source"], par["source"]
    return original_pair(par, name)


def tune(q, rule):
    diff = (np.array(q["source_square"]) - np.array(q["center_square"])) / 4.0
    chosen = diff[:, np.arange(4), rule]
    low = np.round(chosen.sum(0) - chosen.max(0), 10)
    return (low > 0).astype(int).tolist(), low.tolist()


def train(system, D, seed, rate):
    p = original.train(system, D, seed, rate)
    p["use_forward"], p["direction_floor"] = tune(p["switch"], p["source"])
    return p


def encode(levels, positive):
    return (levels + 3 * ((levels > 0) & positive)) / 8.0


def hybrid(values, x, rule, switch, channel=None, stats=None):
    a, p, region = values
    levels = np.asarray(rule, dtype=int)[region]
    bits = encode(levels, np.asarray(switch, dtype=bool)[region])
    if channel is not None:
        channel[:] = bits
        bits = channel
    packed = (8 * bits).astype(int)
    flag = packed >= 3
    level = packed % 3
    assert np.array_equal(level, levels)
    strength = 0.5 * level
    m = x.mean(1)
    if not (m > 0.0).all():
        raise ValueError("empty likelihood row")
    result = a.copy()
    idx = np.flatnonzero(strength)
    if idx.size:
        rate = 1.0 / (1.0 + (x / m[:, None]) @ p)
        other = np.arange(len(x) - 1)
        j = other + (other >= idx[:, None])
        r = rate[j]
        h = r - r.mean(axis=1, keepdims=True)
        base = 0.5 * strength[idx, None]
        ux = (base * (1.0 + h))[:, :, None]
        uy = (base * (1.0 - h))[:, :, None]
        # Divide each factor by its candidate-independent row mean.
        y = (x / m[:, None])[j]
        mean = 1.0
        left = (1.0 - ux) * y + ux * mean
        right = (1.0 - uy) * y + uy * mean
        weights = 0.5 / len(p) + 0.5 * p
        joined = np.sqrt(left * right).prod(1)
        result[idx] = joined
        if flag.any():
            forward = left.prod(1)
            take = flag[idx]
            result[idx[take]] = forward[take]
            if stats is not None:

                def best(q):
                    y = q * weights
                    return np.argmax(np.round(y / y.sum(1, keepdims=True), 12), axis=1)

                flips = int((best(forward[take]) != best(joined[take])).sum())
    if stats is not None:
        stats.extend([len(idx), int(flag.sum()), flips if flag.any() else 0])
    result *= 0.5 / len(p) + 0.5 * p
    return result / result.sum(1, keepdims=True), region, level


def direct_hybrid(parts, w, x, rule, switch):
    g, r, k = original.literal_pool(parts, w, x, rule)
    f, reg, level = original.direct_disagreement(parts, w, x, rule)
    np.testing.assert_array_equal(reg, r)
    np.testing.assert_array_equal(level, k)
    return (
        np.where(np.asarray(switch, dtype=bool)[r, None] & (k[:, None] > 0), f, g),
        r,
        k,
    )


def build(name, system, par, pre, view, ctx, cue, first, row, s, q, draw=None):
    if name in EXISTING:
        tab, bank = anchor.build(
            name, system, par, pre, view, ctx, cue, first, row, s, q, draw
        )
        return tab, bank, tab, bank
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
    power = power_pair(par, name)
    source = source_pair(par, name)
    action, rule = (
        source
        if source is not None
        else power
        if power is not None
        else policies(par, name)
    )
    values = None if name == "table" else data(parts, w, x)
    audit = []

    def posterior(r, channel=None):
        if source is not None:
            if name == "table":
                return direct_hybrid(parts, w, x, r, par["use_forward"])
            if name in ("limited", "limitedhalf", "limited1", "hit_limited"):
                return independent_source(values, x, r, channel)
            if name in ("former", "guarded"):
                return original_source(values, x, r, channel)
            if name == "rank":
                return original.previous_guard.protect(values, x, r, channel)
            if name in ("flat", "flat_fit", "opposite", "positive", "center"):
                way = {"flat": "flat", "flat_fit": "flat", "opposite": "reverse"}.get(
                    name, "target"
                )
                return dissonance(values, x, r, channel, way)
            if name in ("roll", "free", "src0", "src1", "srcpartial", "hit_source"):
                return symmetric(
                    values, x, r, channel, "roll" if name == "roll" else "factors"
                )
            return hybrid(values, x, r, par["use_forward"], channel, audit)
        if power is not None:
            if name == "table":
                return explicit_power(parts, w, x, r)
            return tempered(values, r, channel)
        if name == "table":
            return literal(parts, w, x, r)
        return decide(values, r, channel)

    def project(vals):
        if name == "table":
            return model.data.task.table(None, system[5], vals, cue, par)
        return live.predict(vals, system[4], cue, par, True)

    channel = bank.s[:, 3, 0, 0] if name == "memory" else None
    act_values, region, levels = posterior(action, channel)
    action_tab = project(act_values)
    if name == "memory":
        bank.install(action_tab)
    else:
        bank = core.Channel(pre, view, action_tab)
    bank.branch = "rr"
    bank.region, bank.levels = region, levels
    if name == "memory":
        bank.checks = audit
    if np.array_equal(np.asarray(rule)[region], levels):
        return action_tab, bank, action_tab, bank
    vals, _, _ = posterior(rule)
    if np.array_equal(vals, act_values):
        return action_tab, bank, action_tab, bank
    tab = project(vals)
    if name == "memory":
        # Preserve the actual score path. The recurrent state is reinstalled only
        # after selection, at the point indicated in the calling block.
        return tab, bank, action_tab, bank
    reader = core.Channel(pre, view, tab)
    reader.branch = "rr"
    reader.region, reader.levels = region, levels
    return tab, reader, action_tab, bank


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
        tab, bank, action_tab, action_bank = build(
            name, system, params, pre, view, ctx, cue, first, row, s, q, coin_draw
        )
        if name == "memory":
            gate = bank.checks
            assert len(gate) == 3 and 0 <= gate[2] <= gate[1] <= gate[0] <= 16
            ratio = bank.levels.copy()
            area = bank.region.copy()
            np.testing.assert_array_equal(
                bank.s[:, 3, 0, 0],
                encode(ratio, np.asarray(params["use_forward"], dtype=bool)[area]),
            )
            counts = np.bincount(ratio, minlength=3).tolist()
        if matches(params, name):
            np.testing.assert_array_equal(bank.levels, ratio)
            np.testing.assert_array_equal(bank.region, area)
        if fixed or name == "output":
            j = event.j
        elif name == "full":
            post = cell.direct(cell.posterior(net, event), action_tab)
            j = world.prev.world.best(
                world.prev.world.tied(event, cell.score(net, post, dev, event)), rank
            )
        else:
            j = world.prev.world.best(
                world.prev.world.tied(event, action_bank.score(dev.task, event)), rank
            )
        if name == "memory":
            _, blank, _, blank_action = build(
                "forget", system, params, pre, view, ctx, cue, first, row, s, q
            )
            candidate = request(blank_action, dev, event, rank)
            other = event.j if fixed else candidate
            saved = ctx
            before = bank.read().copy()
            alt_prior = blank_action.read().copy()
        actlog[name] = j
        sig = j.tobytes()
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = rec, g.evidence(net, k, rec, obs)
        rec, like = records[sig]
        if name == "memory":
            if tab is not action_tab:
                bank.install(tab)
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
        if name in ("power1", "src0"):
            np.testing.assert_array_equal(out[name], out["soft"])
            np.testing.assert_array_equal(j, actlog["soft"])
        if fixed and name in (
            "soft",
            "power0",
            "powerhalf",
            "power1",
            "source_act",
            "source_read",
            "cv",
            "src0",
            "srcpartial",
            "src1",
            "prob_power",
            "hit_power",
            "hit_source",
            "limited",
            "limitedhalf",
            "limited1",
            "hit_limited",
            "flat",
            "roll",
            "opposite",
            "flat_fit",
            "former",
            "guarded",
            "positive",
            "center",
            "rank",
            "free",
        ):
            if name == "source_read":
                np.testing.assert_array_equal(out[name], out["memory"])
            assert np.array_equal(j, actlog["memory"])
            for a, b in zip(st[name], st["memory"], strict=True):
                np.testing.assert_array_equal(a, b)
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
    audit.extend(gate)
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = g.start(rng, dev)
    event = event._replace(
        due=event.due * rng.choice([0.495, 0.745, 0.935], len(event.i))
    )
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
        changes=audit[:15],
        checks=[a[7][15:] for a in prefix + groups],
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
        prefix_events=[a[7][8:15] for a in prefix],
        timeline=[a[7][8:15] for a in prefix + groups],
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
            [(23 + i, 23 + (i + 5) % 12, 23 + (i + 9) % 12) for i in range(12)],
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
