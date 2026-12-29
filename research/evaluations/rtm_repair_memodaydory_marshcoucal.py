"""Select the two-step route from executed requests using continuous product errors."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_hazelstilt as fit
import torch
from rtm_repair_memodaydory_ochrehawk import schedule
from rtm_repair_memodaydory_rainpartridge import (
    advance,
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
    update,
    world,
    z,
)

SEEDS = range(136901001, 136901005)
RATES = (0.04, 0.10, 0.21, 0.285)
ARMS = (
    *fit.base.ARMS,
    "loss",
    "given",
    "instant",
    "earlier",
    "stratified",
    "frugal",
    "ownloss",
    "hitpair",
)
base = fit.base
play, grade, CODES = fit.play, fit.grade, fit.CODES


def soft_sample(rng, sr, system, mode, rate):
    dev, cue = layer.data.draw(rng, system[-1], mode, rate)
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.46, 0.73, 0.95], len(event.i)))
    return dev, cue, event, world.ranks(sr)


def partition(a, b, y, equal_hits, different_requests):
    v = (a - b) * (2 * y - a - b)
    same = np.array_equal(a.round(12) >= 0, b.round(12) >= 0)
    cell = (0 if same else 1 if equal_hits else 2) + 3 * int(different_requests)
    return cell, float(v.sum())


def calibrate(system, par, seed, rate):
    pre = core.setup(system[3])
    rng = np.random.default_rng(seed + 40000)
    sr = np.random.default_rng(seed + 80000)
    buckets = np.zeros((2, 6, 3))
    check = 0.0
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
        moves.append([int((a[0] != a[1]).sum()) for a in (requested, second)])

        def losses(dev, items):
            prod = g.c.query(dev, dev.task)[0].prod(-1)
            return [
                -float(((g.c.take(x, dev.task) - prod) ** 2).sum()) for x, _ in items
            ]

        now_loss = losses(now[0], first)
        next_loss = losses(later[0], last)
        scores = grade(now[0], first)
        future = grade(later[0], last)
        for j, (dev, items, hits, errors) in enumerate(
            ((now[0], first, scores, now_loss), (later[0], last, future, next_loss))
        ):
            a, b = [g.c.take(v, dev.task) for v, _ in items]
            y = g.c.query(dev, dev.task)[0].prod(-1)
            cell, diff = partition(a, b, y, hits[0][0] == hits[1][0], moves[-1][j] > 0)
            check = max(check, abs(diff - (errors[0] - errors[1])))
            if cell % 3 == 0:
                assert hits[0][0] == hits[1][0]
            buckets[j, cell] += [1, int(abs(diff) > 1.0e-10), signs[-1] * diff]
        smooth.append(
            [[a, b, a + b, b] for a, b in zip(now_loss, next_loss, strict=True)]
        )
        detailed.append([int(ok[0]) for ok in future])
        values.append(
            [
                [loss, ref, own, own + later_score[0]]
                for (own, ref, loss), later_score in zip(scores, future, strict=True)
            ]
        )
    result = fit.decide(values, signs)
    score = fit.decide(smooth, signs)
    delta = np.array(smooth)[:, 0, 1] - np.array(smooth)[:, 1, 1]
    ties = np.array(detailed)[:, 0] == np.array(detailed)[:, 1]
    check = max(check, float(abs(buckets[:, :, 2].sum(1) - score["margin"][:2]).max()))
    assert check < 1.0e-9 and (buckets[:, :, 0].sum(1) == 24).all()
    result.update(
        buckets=buckets.tolist(),
        product_error=check,
        smooth_margin=score["margin"][:3],
        soft=score["rules"]["instant"],
        immediate=score["rules"]["loss"],
        flat=int((ties & (abs(delta) > 1.0e-10)).sum()),
        changed_hits=int((~ties).sum()),
        smooth_error=score["error"],
    )
    assert abs(sum(result["smooth_margin"][:2]) - result["smooth_margin"][2]) < 1.0e-9
    result.update(
        counts=np.array(counts).reshape(24, 4, 7).sum(0).tolist(),
        changed=np.sum(moves, 0).tolist(),
    )
    return result


def train(system, D, seed, rate):
    par = base.train(system, D, np.random.default_rng(seed + 30000), rate)
    data = calibrate(system, par, seed, rate)
    rule = data["soft"]
    up_rate = data["positive"] / 24.0
    par.update(
        original_rule=par["rule"],
        rule=rule,
        calibration=data,
        eh_rate=up_rate if rule == "up" else 1.0 - up_rate,
    )
    return par


def rule(par, name):
    if name == "ownloss":
        return par["calibration"]["immediate"]
    if name == "hitpair":
        return par["calibration"]["rules"]["pair"]
    if name == "earlier":
        return par["original_rule"]
    if name in ("loss", "given", "instant"):
        return par["calibration"]["rules"][name]
    return par["rule"]


def decision(par, name, trace):
    if name in ("stratified", "frugal"):
        idx = int(round(float(decode(trace)[1:].max()), 12) > par["threshold"])
        margin = par["calibration"]["strata"][idx]
        if not margin and name == "frugal":
            return "ee"
        return "eh" if margin > 0 else "he"
    if name in ("loss", "given", "instant", "earlier", "ownloss", "hitpair"):
        return rule(par, name)
    return name


def build(name, system, par, pre, view, ctx, cue, first, row, s, q, draw=None):
    code = decision(par, name, ctx[3] if name in ("frugal", "stratified") else None)
    return fit.base.build(
        code, system, par, pre, view, ctx, cue, first, row, s, q, draw
    )


def matches(par, name):
    return name in ("external", "table", "full") or (
        name in ("loss", "given", "instant", "earlier", "ownloss", "hitpair")
        and rule(par, name) == par["rule"]
    )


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
    for name in arms:
        ctx = st[name]
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank = build(
            name, system, params, pre, view, ctx, cue, first, row, s, q, coin_draw
        )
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
            amount = 0.25 * int(hit)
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
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = g.start(rng, dev)
    event = event._replace(due=event.due * rng.choice([0.46, 0.73, 0.95], len(event.i)))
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
            [(23 + i, 23 + (i + 7) % 12, 23 + (i + 9) % 12) for i in range(12)],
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
