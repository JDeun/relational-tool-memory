"""Fit next-evidence attenuation with a strictly concave objective."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_wheatrobin as paired
import torch
from rtm_repair_memodaydory_wheatrobin import (
    ARMS as PREVIOUS,
)
from rtm_repair_memodaydory_wheatrobin import (
    CODES,
    LEVELS,
    base,
    build,
    cell,
    choose,
    core,
    d,
    decode,
    dose,
    fit,
    g,
    grade,
    layer,
    layer3,
    live,
    matches,
    model,
    play,
    prior,
    request,
    restart,
    schedule,
    soft_sample,
    split,
    strategy,
    train_routes,
    update,
    world,
    z,
)

Bank, anticipate = paired.Bank, paired.anticipate
SEEDS = range(137901001, 137901005)
RATES = (0.055, 0.115, 0.22, 0.27)
ARMS = (*PREVIOUS, "discrete", "pooled")


def solve(s):
    x = np.asarray(s, float)
    assert np.isfinite(x).all() and np.all((x > -2) & (x < 4))
    if not len(x) or x.sum() == 0:
        return 0.25

    def score(a):
        return (x / (1 + (a - 0.25) * x)).sum() - 4 * (a - 0.25)

    if score(0) <= 0:
        return 0.0
    if score(0.75) >= 0:
        return 0.75
    lo, hi = 0.0, 0.75
    for _ in range(54):
        mid = (lo + hi) / 2
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def predictive(leader, p, z, pi):
    w = 0.8 * p + 0.2 * np.asarray(pi)
    delta = 0.8 * p[leader] * (z[0] - z[leader])
    return float(delta / (w @ z + 0.25 * delta))


def calibrate_amount(system, par, seed, rate):
    rng = np.random.default_rng(seed + 20000)
    sr = np.random.default_rng(seed + 60000)
    pre = core.setup(system[3])
    history = []
    counts = []
    totals = []
    for i in range(24):
        u = (7 * i + 5) % 22
        v = (u + 9) % 22
        w = (u + 15) % 22
        old, notes = layer.history(rng, system[-1], u, rate)
        ctx = base.restart(layer.start(system[3], system[5], old, notes, par), par)
        for mode in (u, v):
            branch = choose(decode(ctx[3]), par, "memory")
            states, _, cost, _ = play(
                system,
                pre,
                par,
                soft_sample(rng, sr, system, mode, rate),
                [(branch, ctx)],
            )
            ctx = states[0]
            counts.append(cost)
        dev, cue, event, rank = soft_sample(rng, sr, system, w, rate)
        first = g.evidence(system[3], system[5], event, cue)
        origin = decode(ctx[3])
        code = choose(origin, par, "memory")
        _, bank = base.build(
            code,
            system,
            par,
            pre,
            core.prepare(pre, event),
            ctx,
            cue,
            first,
            None,
            None,
            None,
        )
        request_id = base.request(bank, dev, event, rank)
        response = z.execute(dev, event, request_id)
        counts.append(fit.count([request_id]))
        like = g.evidence(system[3], system[5], response, cue)
        zobs = split.proof(world.slots(ctx), world.likelihood(like, par), code[1])
        active = base.contradict(bank.key, zobs, origin)
        states = [
            base.advance(kind, ctx, first, like, par, bank)
            for kind in ("external", "plain", "legacy")
        ]
        assert all(
            all(np.array_equal(p[q], states[0][q]) for q in (0, 1, 2)) for p in states
        )
        if not active:
            assert all(np.array_equal(q[3], states[0][3]) for q in states)
        later = soft_sample(rng, sr, system, w if i % 2 else u, rate)
        cases = [(choose(decode(h[3]), par, "memory"), h) for h in states]
        _, observed, cost, requests = play(system, pre, par, later, cases)
        counts.append(cost)
        hits = [x[0] for x in grade(later[0], observed)]
        truth, side, seen = g.c.query(later[0], later[0].task)
        target = truth.prod(-1)
        singles = [
            (g.c.infer(g.c.take(val.round(12), later[0].task), side, seen) == truth)
            .sum(axis=(0, 1))
            .tolist()
            for val, _ in observed
        ]
        assert np.shape(singles) == (3, 2)
        posterior = origin * zobs
        posterior /= posterior.sum()
        moved = []
        for alpha, h in zip(LEVELS, states, strict=True):
            delta = 0.8 * alpha * posterior[bank.key[0]] if active else 0.0
            expected = 0.8 * posterior + 0.2 * np.asarray(par["init_weights"])
            expected[0] += delta
            expected[bank.key[0]] -= delta
            assert np.max(abs(decode(h[3]) - expected)) < 1.0e-12
            moved.append(float(delta))
        losses = [
            float(((g.c.take(val, later[0].task) - target) ** 2).sum())
            for val, _ in observed
        ]
        totals.append(
            [single + [win] for single, win in zip(singles, hits, strict=True)]
        )
        if active:
            Z = split.proof(
                world.slots(states[0]),
                world.likelihood(
                    g.evidence(system[3], system[5], later[2], later[1]), par
                ),
                "e",
            )
            slope = predictive(bank.key[0], posterior, Z, par["init_weights"])
            ratios = np.array([decode(h[3]) @ Z for h in states])
            assert np.allclose(
                ratios / ratios[0],
                1 + (np.array(LEVELS) - 0.25) * slope,
                rtol=1.0e-11,
                atol=1.0e-12,
            )
            history.append(
                {
                    "slope": slope,
                    "j": int(bank.key[0]),
                    "position": i,
                    "wins": hits,
                    "loss": losses,
                    "singles": singles,
                    "route": [b[0] for b in cases],
                    "moved": moved,
                    "requests": [int((a != requests[0]).sum()) for a in requests],
                }
            )
        else:
            assert len(set(hits)) == 1 and len(set(losses)) == 1
    groups = [strategy([x for x in history if int(x["j"] != 1) == i]) for i in range(2)]
    alphas = [
        solve([x["slope"] for x in history if int(x["j"] != 1) == i]) for i in range(2)
    ]
    return {
        "alphas": alphas,
        "shared": solve([x["slope"] for x in history]),
        "events": history,
        "all_hits": np.array(totals).sum(0).tolist(),
        "pool": strategy(history),
        "by": groups,
        "counts": np.array(counts).reshape(24, 4, 7).sum(0).tolist(),
    }


def train(system, D, seed, rate):
    par = train_routes(system, D, seed, rate)
    par["amounts"] = calibrate_amount(system, par, seed, rate)
    return par


def strength(name, par, j):
    if name in ("quarter", "discrete", "pool", "continuous"):
        return LEVELS[dose(name, par, j)]
    a = par["amounts"]
    if name == "pooled":
        return a["shared"]
    return a["alphas"][int(j != 1)]


def transfer(trace, obs):
    zobs, pi, rate, key, active = obs
    w = decode(trace) * zobs
    w /= w.sum()
    if active:
        j = key[0]
        w[0] += rate * w[j]
        w[j] *= 1 - rate
    return base.encode(0.8 * w + 0.2 * np.asarray(pi))


def advance(name, ctx, first, like, par, bank):
    if name in (
        "raw",
        "adapter",
        "old",
        "matched",
        "remove",
        "total",
        "legacy",
        "plain",
    ):
        return base.advance(name, ctx, first, like, par, bank)
    zobs = split.proof(world.slots(ctx), world.likelihood(like, par), bank.branch[1])
    hit = base.contradict(bank.key, zobs, decode(ctx[3]))
    amount = strength(name, par, bank.key[0]) if hit else 0.0
    obs = zobs, par["init_weights"], amount, bank.key, hit
    if name == "memory":
        bank.hit = hit
        bank.amount = amount
        trace = bank.carry(obs, transfer)
    else:
        trace = transfer(ctx[3], obs)
    return world.commit(ctx, like, par["eps"], trace)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    net, _rho, k = system[3:6]
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _, pre, coin = reader
    coin_draw = float(next(coin))
    rank = anchor
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    records, out, actlog = {}, {}, {}
    err = 0.0
    distribution = []
    for name in arms:
        ctx = st[name]
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank = build(
            name, system, params, pre, view, ctx, cue, first, row, s, q, coin_draw
        )
        if name in ("memory", "minimum", "twoway", "random", "globalcheap"):
            distribution.extend([int(code == bank.branch) for code in CODES])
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
        st[name] = advance(name, ctx, first, like, params, bank)
        if name == "memory":
            hit = bank.hit
            amount = bank.amount
            skipped = bank.branch == "eh"
            who = bank.key[0]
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
    audit.extend([int(hit and who == j) for j in (1, 2, 3)])
    audit.append(int(hit and params["transition"] < 1.0))
    audit.append(int(skipped))
    audit.extend([int(amount == 0.75), amount])
    assert len(distribution) == 20 and sum(distribution) == 5
    audit.extend(distribution)
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.51, 0.77, 0.94], len(event.i)))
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
        prefix_events=[a[7][8:] for a in prefix],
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
            [(23 + i, 23 + (i + 7) % 12, 23 + (i + 10) % 12) for i in range(12)],
            cuts,
            strict=True,
        ):
            other = copy.deepcopy(rng)
            sr2 = copy.deepcopy(sr)
            plan = schedule(coin)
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
