"""Uncertain cue read at layer two controls the next layer and a live probe."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_snowydove as gate
import torch

task = gate.task
old = task.old
g, b, z, layer, law, control, fast, d, prev = (
    old.g,
    old.b,
    old.z,
    old.layer,
    old.law,
    old.control,
    old.fast,
    old.d,
    old.prev,
)
SEEDS = range(118101001, 118101005)
ARMS = (
    "memory",
    "external",
    "matched",
    "raw",
    "adapter",
    "hard",
    "no_feedback",
    "fitted",
    "remove",
    "reverse",
    "output",
    "first",
)
INDEX = np.arange(16)


def bins(v):
    return np.minimum(7, (8 * abs(v)).astype(int))


def errors(v, obs):
    i = bins(v).ravel()
    wrong = (np.sign(v) != obs).ravel()
    return (1 + np.bincount(i, weights=wrong, minlength=8)) / (
        2 + np.bincount(i, minlength=8)
    )


def soften(table, risk):
    for i in range(4):
        table = table + risk[:, i, None] * (table[:, INDEX ^ (1 << i)] - table)
    return table


def prepare(seed, rng):
    base, head, D = b.i.fit(seed, rng)
    net, rho = g.train(rng)
    return (base, head, D[0], net, rho, g.f.kernel(rho), g.links(rng)), D[1]


def train(system, D, rng, rate):
    base, head, _, net, _rho, k, wires = system
    data = task.switch(net, k, wires, rng, rate, True)
    par = law.fit(data, False)
    maps = gate.layout(base, head)
    _small, big = gate.train(base, head, D, net, k, par, data, rng, maps)
    obs = np.vstack([r[1] for _, _, seq in data for r in seq])
    x, _ = g.l.extended(rng, obs, 8)
    x = base.layer(base.layer(x, 0), 1)
    par["risk"] = errors((x[:, -1] @ D).numpy(), obs).tolist()
    return par, (D, maps, big)


def predict(weights, rho, logit, params, hard=False):
    tab = (
        prev.key.full(g.signed(weights, rho, np.sign(logit)) * (1 - params["eps"])) / 16
    )
    if hard:
        return tab
    return soften(tab, np.array(params["risk"])[bins(logit)])


def run_layer(base, head, x, maps, big, tab):
    logits = x[:, -1] @ head
    feat = gate.plain(x, logits, maps[0])
    order = (gate.full(feat, tab) @ big > 0).long()
    return gate.route(base, x, logits, maps, order)


def split(first, last, cut, arms, primary):
    def link(a, b):
        return np.concatenate((a[cut:], b[:cut]))

    out = d.splice(first, last, cut, arms, primary)

    def good(n):
        return link(first[1][n], last[1][n]).all(-1)

    ok = good(primary)
    miss = link(first[6], last[6])[:, None]
    out["timeout"] = {
        n: [
            [
                int((ok & ~good(n) & group).sum()),
                int((~ok & good(n) & group).sum()),
                int(np.broadcast_to(group, ok.shape).sum()),
            ]
            for group in (miss, ~miss)
        ]
        for n in arms
    }
    return out


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = g.evidence(net, kernel, event, obs)
    out, actlog, errors = {}, {}, []
    prior = {}
    nexts = {}
    records = {}
    aux = fast.prepare(net)
    initial = st.copy()
    for name in arms:
        state = initial[name]
        idx = id(state)
        if idx not in prior:
            prior[idx] = law.advance(state, first, params)
        p0, h = prior[idx][:2]
        selector = (
            "fitted"
            if name == "fitted"
            else "one"
            if name == "no_feedback"
            else "adaptive"
        )
        weights = law.mix(p0, law.trust(params, h, selector))
        base, head, _, net, rho, _, _ = system
        x, _cue, _args, plain = tokens[3:]
        D, maps, big = reader
        if name in ("raw", "adapter", "first", "remove"):
            j, table, error = prev.decide(
                system,
                tokens,
                weights,
                "external" if name == "first" else name,
                params["eps"],
                fixed,
                aux,
            )
        else:
            v0 = (x[:, -1] @ D).numpy()
            if name == "reverse":
                v0 = v0 * np.array([-1, 1, 1, 1])
            table = predict(weights, rho, v0, params, name == "hard")
            error = 0.0
            if name == "memory":
                signs, _ = run_layer(base, head, x, maps, big, table)
                assert torch.equal(signs, (plain[:, -1] @ head).sign())
            post = control.posterior(net, event, table)
            if fixed or name == "output":
                j = event.j
            elif name == "matched":
                j = b.t.choose(event, task.base_scores(net, post, dev, event))
            else:
                code, ctx = fast.plan(post, dev.task, event, aux)
                j = b.t.choose(event, fast.finish(code, ctx))
        actlog[name] = j
        errors.append(error)
        signature = j.tobytes()
        if signature not in records:
            records[signature] = z.execute(dev, event, j)
        rec = records[signature]
        if name == primary:
            miss = rec.z == 0
        out[name] = b.decode(net, rec, table).round(12)
        if (idx, signature) not in nexts:
            nexts[idx, signature] = law.advance(
                state, g.evidence(net, kernel, rec, obs), params
            )[2]
        st[name] = nexts[idx, signature]
    assert st[primary] is st["external"]
    for tab in (out, actlog):
        assert np.array_equal(tab[primary], tab["external"])
    return (*d.e.grade(dev, out, actlog, primary, max(errors)), miss)


def batch(system, rng, mode, rate):
    dev, obs, event, *rest = layer.batch(system, rng, mode, rate)
    return dev, obs, task.pressure(event, rng), *rest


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
    arms=ARMS,
    primary="memory",
    executor=block,
):
    net, _, k, wires = system[3:]
    old, g0 = layer.history(rng, wires, u, rate)
    p = layer.start(net, k, old, g0, params)
    anchor = None
    start = (g.reset(p, 35), 0.5)
    st = {n: start for n in arms}
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = [
        step(st, batch(system, rng, mode, rate))
        for mode in [u] * stable + [v] + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(d.N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = batch(system, rng, m, rate)
        stay = batch(system, other, shift, rate)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    for name in arms:
        for x, y in zip(groups[0][5][name], groups[1][5][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [split(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = d.g.o.total(rows)
    total.update(
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = prepare(seed, rng)
    with torch.no_grad():
        params, reader = train(system, D, rng, rate)
        run = partial(block, reader=reader)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(task.paths(True), cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(
                assess(system, rng, u, v, w, cut, params, rate, False, executor=run)
            )
            same.append(
                assess(system, other, u, v, w, cut, params, rate, True, executor=run)
            )
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(
        *(trial(s, r) for s, r in zip(seeds, task.RATES, strict=True)), strict=True
    )
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
