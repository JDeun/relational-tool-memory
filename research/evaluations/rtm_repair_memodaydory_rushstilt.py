"""Move trust lost after a real check into a better supported observed memory."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_bronzerail as previous
import torch
from rtm_repair_memodaydory_bronzerail import (
    CODES,
    base,
    build,
    cell,
    core,
    d,
    decode,
    g,
    layer,
    layer3,
    live,
    matches,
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

SEEDS = range(138901001, 138901005)
RATES = (0.05, 0.14, 0.195, 0.275)
ARMS = (*previous.ARMS, "long", "support", "confirmed", "blanked", "byweight")


def recipient(j, index, w, evidence, prefer_mass=False):
    if index == 0:
        return 0
    scale = float(w @ evidence)
    cutoff = max(1.0, round(float(evidence[j] / scale), 12))
    selected = 0
    best = -1.0
    for k in (1, 2, 3):
        if k == j or (index == 1 and (k == 3 or (j == 3 and k == 2))):
            continue
        ratio = round(float(evidence[k] / scale), 12)
        if ratio <= cutoff:
            continue
        score = ratio if not prefer_mass else float(w[k] * evidence[k])
        if score > best:
            best, selected = score, k
    return selected


def shift(t, obs):
    zz, pi, j, target, rate = obs
    w = decode(t) * zz
    w /= w.sum()
    amount = w[j] * rate
    w[j] -= amount
    w[target] += amount
    return base.encode(0.8 * w + 0.2 * np.asarray(pi))


def advance(name, ctx, first, like, par, bank, index):
    if name in (
        "raw",
        "adapter",
        "old",
        "matched",
        "remove",
        "total",
        "legacy",
        "plain",
        "quarter",
        "recent",
        "early",
        "late",
        "start",
        "later",
        "longhigh",
        "capped",
        "other",
        "long",
    ):
        return previous.advance(name, ctx, first, like, par, bank, index)
    zz = split.proof(world.slots(ctx), world.likelihood(like, par), bank.branch[1])
    w = decode(ctx[3])
    j = bank.key[0]
    hit = base.contradict(bank.key, zz, w)
    active = hit and (index > 0 or j == 1)
    dest = (
        recipient(j, index, w, zz, name == "byweight")
        if active and name != "support"
        else 0
    )
    if name in ("blanked", "confirmed"):
        active = bool(dest)
    if name == "blanked":
        dest = 0
    amount = 0.25 if active else 0.0
    obs = zz, par["init_weights"], j, dest, amount
    if name == "memory":
        bank.hit = hit
        bank.amount = amount
        bank.receiver = dest
        trace = bank.carry(obs, shift)
    else:
        trace = shift(ctx[3], obs)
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
    distribution = []
    for name in arms:
        ctx = st[name]
        cue = (
            adapt if name == "adapter" else obs if name in ("table", "raw") else inputs
        )
        tab, bank = build(
            name, system, params, pre, view, ctx, cue, first, row, s, q, coin_draw
        )
        if name in ("memory", "quarter", "recent", "early", "start"):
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
        st[name] = advance(name, ctx, first, like, params, bank, index)
        if name == "memory":
            hit = bank.hit
            amount = bank.amount
            dest = bank.receiver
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
    audit.extend([index, who, int(amount > 0), dest])
    assert len(distribution) == 20 and sum(distribution) == 5
    audit.extend(distribution)
    return (*d.e.grade(dev, out, actlog, primary, err), miss, audit)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = g.start(rng, dev)
    event = event._replace(
        due=event.due * rng.choice([0.54, 0.78, 0.935], len(event.i))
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
        changes=audit,
        prefix_events=[a[7][8:] for a in prefix],
        timeline=[a[7][8:17] for a in prefix + groups],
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
            [(23 + i, 23 + (i + 7) % 12, 23 + (i + 3) % 12) for i in range(12)],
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
