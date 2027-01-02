"""Same devices after a third regime, with policy-specific observed updates."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_quartztern as fast
import rtm_repair_memodaydory_sunsetcrake as d
import torch

g, key, b, z, model, layer, control = (
    fast.g,
    fast.key,
    fast.b,
    fast.z,
    fast.model,
    fast.layer,
    fast.control,
)
SEEDS = range(115101001, 115101005)
ARMS = (
    "memory",
    "external",
    "matched",
    "raw",
    "adapter",
    "no_feedback",
    "remove",
    "reverse",
    "output",
    "baseline",
)


def train(system, rng, rate):
    data = model.samples(rng, system[3], system[5], system[6], rate)
    return [
        model.pick(data, model.base.GRID, lambda x, t: model.base.costs(x, t, True)),
        model.pick(data, model.old.GRID, model.costs),
    ]


def decide(system, tokens, weights, name, eps, fixed, aux):
    dev, obs, event, x, cue, args, plain = tokens
    base, head, _, net, rho, k, _ = system
    bits = cue.numpy()
    err = 0.0
    if name == "adapter":
        tab = (1 - eps) * g.fit.t.tree(weights @ g.P @ k[15].T, bits) + eps / 16
    elif name == "remove":
        tab = np.full((len(weights), 16), 1 / 16)
    elif name in ("raw", "baseline"):
        tab = (1 - eps) * g.fit.t.tables(k, weights @ g.P, obs) + eps / 16
    else:
        if name == "reverse":
            bits = bits * np.array([-1, 1, 1, 1])
        tab = key.full(g.signed(weights, rho, bits) * (1 - eps)) / 16
    if name in ("memory", "external", "no_feedback", "raw", "baseline"):
        post = control.posterior(net, event, tab)
        code, ctx = fast.plan(post, dev.task, event, aux)
        if name == "no_feedback":
            code = fast.plan(b.e.posterior(net, event)[1], dev.task, event, aux)[0]
        if name == "memory":
            y, live, saved, code = control.circuit(args, code)
            logits = g.fit.a.replay(base, x, y) @ head
            err = float(abs(logits - plain @ head).max())
            assert err < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
        j = b.t.choose(event, fast.finish(code, ctx))
        if name == "memory":
            control.undo(live, args, saved)
    else:
        j = key.choose(net, event, dev, tab)
    if fixed or name == "output":
        j = event.j
    return j, tab, err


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
        par = params[int(name != "baseline")]
        scan = g.scan if name == "baseline" else model.scan
        pair, e = par["pair"], par["eps"]
        state = initial[name]
        idx = id(state)
        if idx not in prior:
            prior[idx] = scan(state, first, pair, e)[0]
        j, table, error = decide(system, tokens, prior[idx], name, e, fixed, aux)
        actlog[name] = j
        errors.append(error)
        signature = j.tobytes()
        if signature not in records:
            records[signature] = z.execute(dev, event, j)
        rec = records[signature]
        out[name] = b.decode(net, rec, table).round(12)
        if (idx, signature) not in nexts:
            joint = g.evidence(net, kernel, rec, obs)
            nexts[idx, signature] = scan(state, joint, pair, e)[1]
        st[name] = nexts[idx, signature]
    for tab in (st, out, actlog):
        assert np.array_equal(tab[primary], tab["external"])
    return d.e.grade(dev, out, actlog, primary, max(errors))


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
    p = [layer.start(net, k, old, g0, par) for par in params]
    anchor = None
    start = [g.reset(t, 35) for t in p]
    st = {n: start[int(n != "baseline")] for n in arms}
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
        for x, y in zip(groups[0][-1][name], groups[1][-1][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [d.splice(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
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
        params = train(system, rng, rate)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(model.PATHS, cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(assess(system, rng, u, v, w, cut, params, rate, False))
            same.append(assess(system, other, u, v, w, cut, params, rate, True))
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(
        *(trial(s, r) for s, r in zip(seeds, model.RATES, strict=True)), strict=True
    )
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
