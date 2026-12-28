"""Pair each exogenous policy coin across both futures and adapt the attenuation dose."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_cloudspoonbill as prior
import rtm_repair_memodaydory_deltawren as split
import rtm_repair_memodaydory_heathlinnet as world
import rtm_repair_memodaydory_jasperauk as mem
import torch
from rtm_repair_memodaydory_rubypewee import (
    c,
    cell,
    core,
    d,
    g,
    layer,
    layer3,
    live,
    model,
    z,
)

SEEDS = range(135701001, 135701005)
RATES = (0.07, 0.135, 0.205, 0.29)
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
    "reset",
    "forget",
    "negative",
    "remove",
    "reverse",
    "output",
    "legacy",
    "ee",
    "eh",
    "he",
    "hh",
    "swapped",
    "random",
    "best",
    "previous",
)


def encode(w):
    return np.log(w[1:] / w[0])


def decode(t):
    v = np.empty(4)
    v[0] = 0.0
    v[1:] = t
    w = np.exp(v - v.max())
    return w / w.sum()


def restart(p, par):
    a, b, s, _, h = c.start(p)
    return a, b, s, np.asarray(par["initial"]), h


def choose(w, par, mode, draw=None):
    if mode in split.PAIRS:
        return mode
    if mode == "best":
        return par["best"]
    if mode == "random":
        assert draw is not None
        return "eh" if draw < par["eh_rate"] else "he"
    strong = round(float(w[1:].max()), 12) > par["threshold"]
    if mode == "previous":
        return "ee" if strong else "hh"
    flip = (
        mode == "down"
        if mode in ("up", "down")
        else (par["rule"] == "down") != (mode == "swapped")
    )
    return "eh" if strong != flip else "he"


def anticipate(w, z):
    j = 1 + int((w[1:] * z[1:]).argmax())
    return j, round(float(z[j] / (w @ z)), 12)


def contradict(key, z, w):
    if z is None:
        return False
    j, r = key
    return bool(r >= 1 and round(float(z[j] / (w @ z)), 12) < r)


def strength(key, z, w):
    if z is None:
        return 0.0
    j, r = key
    after = round(float(z[j] / (w @ z)), 12)
    if r < 1 or after >= r:
        return 0.0
    return min(0.75, 1 - (after / r) ** 4)


def schedule(generator):
    a = generator.random(7)
    return (*a[:5], a[5], a[5], a[6], a[6])


def next_odds(trace, obs):
    z, pi, rate, key, mode = obs
    if z is None:
        return trace.copy()
    if rate == 1.0:
        return encode(np.asarray(pi))
    before = decode(trace)
    w = before * z
    w /= w.sum()
    if mode != "plain" and contradict(key, z, before):
        j = key[0]
        if mode == "total":
            return encode(np.asarray(pi))
        gamma = (
            0.75
            if mode == "legacy"
            else 0.25
            if mode == "quarter"
            else strength(key, z, before)
        )
        w[0] += gamma * w[j]
        w[j] *= 1 - gamma
    return encode((1 - rate) * w + rate * np.asarray(pi))


def fit_weights(data):
    pi = np.ones(4) / 4
    for _ in range(6):
        pi = world.norm(1 + world.norm(pi * data).sum(0))
    return pi


def train(system, D, rng, rate):
    par, seq = c.a.world.train(system, D, rng, rate, True)
    net, k = system[3], system[5]
    pre = core.setup(net)
    training = []
    held = []
    for i, (old, _, blocks) in enumerate(seq):
        ctx = c.start(layer3.posterior(old, par))
        path = []
        for dev, cue, event, like in blocks:
            parts = world.slots(ctx)
            zobs = world.evidence(parts, world.likelihood(like, par))
            if i < 18:
                training.append(zobs)
            else:
                first = g.evidence(net, k, event, cue)
                rec = z.execute(dev, event, event.j)
                assert np.array_equal(g.evidence(net, k, rec, cue), like)
                path.append(
                    (parts, dev, cue, first, event, rec, world.likelihood(like, par))
                )
            ctx = world.commit(ctx, like, par["eps"], ctx[3])
        if path:
            held.append(path)
    assert len(held) == 6
    pi = fit_weights(np.array(training))
    init = encode(pi)
    par["threshold"] = round(float(pi[1:].max()), 12)

    policies = {}
    for mode in ("up", "down", "ee", "hh", "eh", "he"):
        loss = eh = n = 0
        for path in held:
            trace = init
            for parts, dev, cue, first, event, rec, end in path:
                prior_w = decode(trace)
                branch = choose(prior_w, par, mode)
                eh += int(branch == "eh")
                n += 1
                w, zl = split.read(parts, prior_w, world.likelihood(first, par), branch)
                zobs = split.proof(parts, end, branch[1])
                key = anticipate(prior_w, zl)
                tab = live.predict(w, system[4], cue, par, True)
                v = core.Channel(pre, core.prepare(pre, event), tab).update(rec)
                truth = g.c.query(dev, dev.task)[0].prod(-1)
                loss += float(((g.c.take(v, dev.task) - truth) ** 2).sum())
                trace = next_odds(trace, (zobs, pi, 0.2, key, "quarter"))
        policies[mode] = [loss, eh, n]
    rule = min(("up", "down"), key=lambda u: policies[u][0])
    best = min(("ee", "hh", "eh", "he"), key=lambda u: policies[u][0])
    par.update(
        init_weights=pi.tolist(),
        initial=init.tolist(),
        policies=policies,
        transition=0.2,
        rule=rule,
        best=best,
        eh_rate=policies[rule][1] / policies[rule][2],
    )
    return par


class Bank(mem.Recurrent):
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


def update(name, bank, rec):
    return bank.update(rec)


def advance(name, ctx, first, like, par, bank):
    if name in ("raw", "adapter"):
        return c.advance(name, ctx, first, like, par)
    if name == "old":
        return prior.advance("memory", ctx, first, like, par["old"], bank)
    mode = (
        name
        if name in ("plain", "quarter", "legacy")
        else "plain"
        if name in ("matched", "remove")
        else "memory"
    )
    rate = 0.2
    zobs = split.proof(world.slots(ctx), world.likelihood(like, par), bank.branch[1])
    obs = zobs, par["init_weights"], rate, bank.key, mode
    if name == "memory":
        bank.amount = strength(bank.key, zobs, decode(ctx[3]))
        bank.hit = bank.amount > 0
        trace = bank.carry(obs, next_odds)
    else:
        trace = next_odds(ctx[3], obs)
    return world.commit(ctx, like, par["eps"], trace)


def request(bank, dev, event, rank):
    return world.prev.world.best(
        world.prev.world.tied(event, bank.score(dev.task, event)), rank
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
        if name in ("external", "full", "table"):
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
        if name in ("external", "table", "full"):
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
    event = event._replace(due=event.due * rng.choice([0.50, 0.75, 0.93], len(event.i)))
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
        params = train(system, D, np.random.default_rng(seed + 30000), rate)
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
            [(23 + i, 23 + (i + 4) % 12, 23 + (i + 8) % 12) for i in range(12)],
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
