"""Use constant attenuation when only source weighting reverses a shared leader."""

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

SEEDS = range(146901001, 146901005)
RATES = (0.075, 0.115, 0.235, 0.295)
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


from rtm_repair_memodaydory_sablebrookfinch import (
    direct_disagreement,
    dissonance,
    explicit_power,
    independent_source,
    matches,
    original_source,
    policies,
    power_pair,
    tempered,
    train,
)
from rtm_repair_memodaydory_sablebrookfinch import (
    source_pair as original_pair,
)


def source_pair(par, name):
    if name == "free":
        return par["source"], par["source"]
    return original_pair(par, name)


def leader(q):
    y = np.round(q, 12)
    top = y.argmax(1)
    unique = (y == y.max(1, keepdims=True)).sum(1) == 1
    return np.where(unique, top, -1)


def protect(values, x, rule, channel=None, stats=None, dense=False):
    a, p, _ = values
    chosen, r, k = dissonance(values, x, rule, channel, all_rows=dense)
    weight = 0.5 / len(p) + 0.5 * p
    raw = a * weight
    raw /= raw.sum(1, keepdims=True)
    if dense:
        chosen[k == 0] = raw[k == 0]
    base = leader(raw)
    best = leader(chosen)
    conflict = (k > 0) & (best >= 0) & (base >= 0) & (best != base)
    rows = np.arange(len(x)) if dense else np.flatnonzero(conflict)
    changed = 0
    if rows.size:
        col = np.arange(len(x) - 1)
        j = col + (col >= rows[:, None])
        u = 0.25 * k[rows, None, None]
        constant = ((1.0 - u) * x[j] + u * x.mean(1)[j, None]).prod(1) * weight
        constant /= constant.sum(1, keepdims=True)
        use = conflict[rows] & (leader(constant) == base[rows])
        chosen[rows[use]] = constant[use]
        changed = int(use.sum())
    if stats is not None:
        stats.extend([int((k > 0).sum()), int(conflict.sum()), changed])
    return chosen, r, k


def explicit_protection(parts, w, x, rule):
    q, r, k = direct_disagreement(parts, w, x, rule)
    n = x.shape[1]
    p = (
        sum(parts[i] * w[i] for i in (1, 2, 3)) / sum(w[1:])
        if sum(w[1:])
        else np.full(n, 1.0 / n)
    )

    def top(v):
        y = np.round(v / v.sum(), 12)
        ids = np.flatnonzero(y == max(y))
        return int(ids[0]) if len(ids) == 1 else -1

    for i, lev in enumerate(k):
        if lev == 0:
            continue
        z = np.delete(x, i, axis=0)
        a = lev / 4.0
        raw = (p + 1.0 / n) * z.prod(0)
        flat = (p + 1.0 / n) * (z + a * (z.mean(1, keepdims=True) - z)).prod(0)
        before, after, ctrl = map(top, (raw, q[i], flat))
        if 0 <= before == ctrl and after >= 0 and after != before:
            q[i] = flat / flat.sum()
    return q, r, k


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
                return explicit_protection(parts, w, x, r)
            if name in ("limited", "limitedhalf", "limited1", "hit_limited"):
                return independent_source(values, x, r, channel)
            if name in ("former", "guarded"):
                return original_source(values, x, r, channel)
            way = {
                "flat": "flat",
                "roll": "roll",
                "opposite": "reverse",
                "flat_fit": "flat",
            }.get(name, "target")
            if name in (
                "flat",
                "roll",
                "opposite",
                "flat_fit",
                "free",
                "src0",
                "src1",
                "srcpartial",
                "hit_source",
            ):
                return dissonance(values, x, r, channel, way)
            return protect(values, x, r, channel, audit)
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
            np.testing.assert_array_equal(bank.s[:, 3, 0, 0], 0.5 * ratio)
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
        due=event.due * rng.choice([0.445, 0.785, 0.945], len(event.i))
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
