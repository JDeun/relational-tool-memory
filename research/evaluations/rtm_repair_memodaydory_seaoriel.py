"""Matched-policy trial of constant and adaptive trust with preprojection routing."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_brownbunting as prev
import rtm_repair_memodaydory_glaciercrow as early
import torch

mid = early.mid
law, forecast = mid.law, mid.forecast
g, b, z, layer, control, fast, d = (
    prev.g,
    prev.b,
    prev.z,
    prev.layer,
    prev.control,
    prev.fast,
    prev.d,
)
SEEDS = range(116901001, 116901005)
ARMS = prev.ARMS + ("quarter", "mean", "fitted")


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


def block(system, tokens, st, p, anchor, params, arms, primary, fixed):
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
            name
            if name in ("quarter", "mean", "fitted")
            else "one"
            if name in ("no_feedback", "baseline")
            else "adaptive"
        )
        weights = law.mix(p0, law.trust(params, h, selector))
        if name == "memory":
            base, head, _, net, rho, _, _ = system
            x, cue, _args, plain = tokens[3:]
            table = (
                prev.key.full(g.signed(weights, rho, cue.numpy()) * (1 - params["eps"]))
                / 16
            )
            code, ctx = fast.plan(
                control.posterior(net, event, table), dev.task, event, aux
            )
            norm = early.canonical(code)
            signs, got, _ = early.route(
                base, head, x, mid.last.compile_maps(base, head), norm
            )
            assert np.array_equal(got, norm)
            assert torch.equal(signs, (plain[:, -1] @ head).sign())
            error = 0.0
            j = event.j if fixed else b.t.choose(event, fast.finish(got, ctx))
        else:
            mode = (
                "external"
                if name in ("no_feedback", "quarter", "mean", "fitted")
                else name
            )
            j, table, error = prev.decide(
                system, tokens, weights, mode, params["eps"], fixed, aux
            )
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
            nexts[idx, signature] = forecast(
                state, g.evidence(net, kernel, rec, obs), params
            )[2]
        st[name] = nexts[idx, signature]
    assert st[primary] is st["external"]
    for tab in (out, actlog):
        assert np.array_equal(tab[primary], tab["external"])
    return (*d.e.grade(dev, out, actlog, primary, max(errors)), miss)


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
        step(st, layer.batch(system, rng, mode, rate))
        for mode in [u] * stable + [v] + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(d.N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = layer.batch(system, rng, m, rate)
        stay = layer.batch(system, other, shift, rate)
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
    system = g.setup(seed, rng)
    with torch.no_grad():
        params = mid.train(system, rng, rate)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(law.paths(True), cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(assess(system, rng, u, v, w, cut, params, rate, False))
            same.append(assess(system, other, u, v, w, cut, params, rate, True))
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(
        *(trial(s, r) for s, r in zip(seeds, law.RATES, strict=True)), strict=True
    )
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
