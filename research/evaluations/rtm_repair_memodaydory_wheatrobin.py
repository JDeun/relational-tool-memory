"""Learn the weakening amount on separate intervention pairs after fitting the routes."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_hazelstilt as fit
import torch
from rtm_repair_memodaydory_ochrehawk import schedule
from rtm_repair_memodaydory_rainpartridge import (
    anticipate,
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
    split,
    update,
    world,
    z,
)

SEEDS = range(137701001, 137701005)
RATES = (0.06, 0.13, 0.19, 0.295)
ARMS = (
    *fit.base.ARMS,
    "minimum",
    "globalmin",
    "globalcheap",
    "immediate",
    "twoway",
    "assigned",
    "counts",
    "quarter",
    "pool",
    "continuous",
)
base = fit.base
play, grade, CODES = fit.play, fit.grade, split.PAIRS


def soft_sample(rng, sr, system, mode, rate):
    dev, cue = layer.data.draw(rng, system[-1], mode, rate)
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.47, 0.74, 0.98], len(event.i)))
    return dev, cue, event, world.ranks(sr)


def shortlist(errors):
    a = np.array(errors, dtype=float).reshape(-1, 4)
    if not len(a):
        return {"n": 0, "minimum": 0, "cheap": 0, "diff": [0.0] * 4, "limit": [0.0] * 4}
    totals = a.sum(0)
    best = int(np.flatnonzero(totals <= totals.min() + 1.0e-10)[0])
    gap = a - a[:, [best]]
    limit = gap.std(0, ddof=1) * np.sqrt(len(a)) if len(a) > 1 else np.zeros(4)
    excess = gap.sum(0)
    cheap = int(np.flatnonzero(excess <= limit + 1.0e-10)[0])
    return {
        "n": len(a),
        "minimum": best,
        "cheap": cheap,
        "diff": excess.tolist(),
        "limit": limit.tolist(),
    }


def policies(losses, signs, binary):
    errors = np.array(losses)
    state = (np.array(signs) > 0).astype(int)
    by = [shortlist(errors[state == i].sum(2)) for i in (0, 1)]
    early = [shortlist(errors[state == i, :, 0]) for i in (0, 1)]
    all_groups = shortlist(errors.sum(2))

    def oriented(rule):
        return [2, 1] if rule == "up" else [1, 2]

    arms = {
        "memory": [q["cheap"] for q in by],
        "minimum": [q["minimum"] for q in by],
        "immediate": [q["minimum"] for q in early],
        "globalmin": [all_groups["minimum"]] * 2,
        "globalcheap": [all_groups["cheap"]] * 2,
        "twoway": oriented(binary["soft"]),
        "assigned": oriented(binary["rules"]["loss"]),
        "counts": oriented(binary["rules"]["pair"]),
    }
    arms["swapped"] = arms["memory"][::-1]
    freq = np.bincount(np.array(arms["memory"])[state], minlength=4)
    assert freq.sum() == len(signs)
    return {
        "routes": arms,
        "frequency": freq.tolist(),
        "groups": by,
        "immediate_groups": early,
        "pool": all_groups,
    }


def calibrate(system, par, seed, rate):
    pre = core.setup(system[3])
    rng = np.random.default_rng(seed + 40000)
    sr = np.random.default_rng(seed + 80000)
    errors = []
    smooth = []
    detailed = []
    signs = []
    values = []
    counts = []
    moves = []
    for i in range(24):
        u = (5 * i + 3) % 22
        v = (u + 7) % 22
        w = (u + 13) % 22
        old, notes = layer.history(rng, system[-1], u, rate)
        ctx = base.restart(layer.start(system[3], system[5], old, notes, par), par)
        for mode in (u, v):
            states, _, cost, _ = play(
                system,
                pre,
                par,
                soft_sample(rng, sr, system, mode, rate),
                [("ee", ctx)],
            )
            ctx = states[0]
            counts.append(cost)
        strength = round(float(base.decode(ctx[3])[1:].max()), 12)
        signs.append(1 if strength > par["threshold"] else -1)
        initial = ctx[3].copy()
        now = soft_sample(rng, sr, system, w, rate)
        states, first, cost, requested = play(
            system, pre, par, now, [(c, ctx) for c in CODES], True
        )
        assert np.array_equal(initial, ctx[3])
        counts.append(cost)
        later = soft_sample(rng, sr, system, w if i % 2 else u, rate)
        _, last, cost, second = play(
            system, pre, par, later, [("ee", q) for q in states]
        )
        counts.append(cost)
        moves.append([int((a[1] != a[2]).sum()) for a in (requested, second)])
        for n in (0, 2):
            assert np.array_equal(requested[n], requested[n + 1])
            assert np.array_equal(first[n][0], first[n + 1][0])

        def losses(dev, items):
            prod = g.c.query(dev, dev.task)[0].prod(-1)
            return [
                -float(((g.c.take(x, dev.task) - prod) ** 2).sum()) for x, _ in items
            ]

        now_loss = losses(now[0], first)
        next_loss = losses(later[0], last)
        scores = grade(now[0], first)
        future = grade(later[0], last)
        errors.append([[-n, -l] for n, l in zip(now_loss, next_loss, strict=True)])
        smooth.append(
            [
                [a, b, a + b, b]
                for a, b in zip(now_loss[1:3], next_loss[1:3], strict=True)
            ]
        )
        detailed.append([int(ok[0]) for ok in future[1:3]])
        values.append(
            [
                [loss, ref, own, own + later_score[0]]
                for (own, ref, loss), later_score in zip(
                    scores[1:3], future[1:3], strict=True
                )
            ]
        )
    result = fit.decide(values, signs)
    score = fit.decide(smooth, signs)
    result.update(
        smooth_margin=score["margin"][:3],
        soft=score["rules"]["instant"],
        immediate=score["rules"]["loss"],
        smooth_error=score["error"],
    )
    result.update(policies(errors, signs, result))
    result.update(
        counts=np.array(counts).reshape(24, 4, 7).sum(0).tolist(),
        changed=np.sum(moves, 0).tolist(),
    )
    return result


def train_routes(system, D, seed, rate):
    par = base.train(system, D, np.random.default_rng(seed + 30000), rate)
    data = calibrate(system, par, seed, rate)
    par.update(
        original_rule=par["rule"],
        rule=data["soft"],
        calibration=data,
        eh_rate=data["frequency"][1] / 24.0,
    )
    return par


def choose(w, par, mode, draw=None):
    if mode in CODES:
        return mode
    if mode == "best":
        return par["best"]
    if mode == "random":
        assert draw is not None and 0 <= draw < 1
        residual = 24 * draw
        for k, n in zip(CODES, par["calibration"]["frequency"], strict=True):
            residual -= n
            if residual < 0:
                return k
        raise AssertionError("invalid probability")
    high = int(round(float(w[1:].max()), 12) > par["threshold"])
    if mode == "previous":
        return "ee" if high else "hh"
    table = par["calibration"]["routes"]
    return CODES[table.get(mode, table["memory"])[high]]


class Bank(base.mem.Recurrent):
    def route(self, parts, x, rho, cue, par):
        w = decode(self.trace)
        self.branch = choose(w, par, "memory")
        weights, zl = split.read(parts, w, x, self.branch)
        self.s[0, 3, 0, 0], self.ratio = anticipate(w, zl)
        tab = live.predict(weights, rho, cue, par, True)
        self.install(tab)
        return tab

    @property
    def key(self):
        return int(self.s[0, 3, 0, 0]), self.ratio


def build(name, system, par, pre, view, ctx, cue, first, row, s, q, draw=None):
    if name in ("raw", "adapter"):
        return prior.build(name, system, par, pre, view, ctx, cue, first, row, s, q)
    if name == "old":
        return prior.build(
            "memory", system, par["old"], pre, view, ctx, cue, first, row, s, q
        )
    parts = world.slots(ctx)
    L = world.likelihood(first, par)
    if name == "memory":
        bank = Bank(pre, view, ctx[3])
        return bank.route(parts, L, system[4], cue, par), bank
    if name == "forget":
        w = np.full(4, 0.25)
    elif name == "reset":
        w = np.asarray(par["init_weights"])
    else:
        w = decode(-ctx[3] if name == "negative" else ctx[3])
    if name == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    branch = choose(w, par, name, draw)
    if name == "table":
        weights, zl = split.reference(parts, w, L, branch)
        tab = model.data.task.table(None, system[5], weights, cue, par)
    else:
        weights, zl = split.read(parts, w, L, branch, name not in ("matched", "remove"))
        if name == "remove":
            weights = np.broadcast_to(layer3.UNIFORM, L.shape)
        tab = live.predict(weights, system[4], cue, par, True)
    bank = core.Channel(pre, view, tab)
    bank.branch = branch
    bank.key = None if zl is None else anticipate(w, zl)
    return tab, bank


LEVELS = (0.25, 0.0, 0.75)
MODES = ("memory", "plain", "legacy")


def strategy(summary):
    wins = np.array([s["wins"] for s in summary], int).reshape(-1, 3).sum(0)
    loss = np.array([s["loss"] for s in summary], float).reshape(-1, 3).sum(0)
    return {
        "n": len(summary),
        "hits": wins.tolist(),
        "loss": loss.tolist(),
        "winner": int(wins.argmax()),
        "smooth": int(np.flatnonzero(loss <= loss.min() + 1.0e-10)[0]),
    }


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
            history.append(
                {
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
    return {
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


def dose(name, par, j):
    if name == "quarter":
        return 0
    if name == "pool":
        return par["amounts"]["pool"]["winner"]
    return par["amounts"]["by"][int(j != 1)][
        "smooth" if name == "continuous" else "winner"
    ]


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
    selected = dose(name, par, bank.key[0])
    obs = zobs, par["init_weights"], 0.2, bank.key, MODES[selected]
    if name == "memory":
        bank.hit = base.contradict(bank.key, zobs, decode(ctx[3]))
        bank.amount = LEVELS[selected] if bank.hit else 0.0
        trace = bank.carry(obs, base.next_odds)
    else:
        trace = base.next_odds(ctx[3], obs)
    return world.commit(ctx, like, par["eps"], trace)


def matches(par, name):
    if name in ("external", "full", "table"):
        return True
    mapping = par["calibration"]["routes"]
    return name in mapping and name != "memory" and mapping[name] == mapping["memory"]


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
    event = event._replace(due=event.due * rng.choice([0.47, 0.74, 0.98], len(event.i)))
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
            [(23 + i, 23 + (i + 5) % 12, 23 + (i + 9) % 12) for i in range(12)],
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
