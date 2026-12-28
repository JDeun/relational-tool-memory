"""Predictive trust versus blanket acceptance on a matched tool stream."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_brownbunting as prev
import rtm_repair_memodaydory_duskyrail as keys
import torch

g, b, z, layer, model, control, fast, d = (
    prev.g,
    prev.b,
    prev.z,
    prev.layer,
    prev.model,
    prev.control,
    prev.fast,
    prev.d,
)
SEEDS = range(115501001, 115501005)
ARMS = prev.ARMS


def forecast(state, like, params):
    s, trust = state
    e = params["eps"]
    prior, new, _ = model.scan(s, like, params["pair"], e)
    ratio = e + (1 - e) * 16 * (prior * like).sum(1)
    values = []
    for r in ratio:
        values.append(trust)
        trust = 0.05 + 0.9 * (trust * r) / (1 - trust + trust * r)
    mass = np.array(values)[:, None]
    mixed = prior * mass
    mixed[:, 22] += 1 - mass[:, 0]
    return mixed, prior, (new, trust)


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
            prior[idx] = forecast(state, first, params)
        weights = prior[idx][int(name in ("no_feedback", "baseline"))]
        if name == "memory":
            base, head, _, net, rho, _, _ = system
            x, cue, args, plain = tokens[3:]
            table = (
                prev.key.full(g.signed(weights, rho, cue.numpy()) * (1 - params["eps"]))
                / 16
            )
            code, ctx = fast.plan(
                control.posterior(net, event, table), dev.task, event, aux
            )
            y, live, bak, got, _ = keys.circuit(args, code)
            assert np.array_equal(got, code)
            j = b.t.choose(event, fast.finish(got, ctx))
            logits = g.fit.a.replay(base, x, y) @ head
            error = float(abs(logits - plain @ head).max())
            assert error < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
            keys.undo(live, args[0][:, 7], bak)
        else:
            mode = "external" if name == "no_feedback" else name
            j, table, error = prev.decide(
                system, tokens, weights, mode, params["eps"], False, aux
            )
        actlog[name] = j
        errors.append(error)
        signature = j.tobytes()
        if signature not in records:
            records[signature] = z.execute(dev, event, j)
        rec = records[signature]
        out[name] = b.decode(net, rec, table).round(12)
        if (idx, signature) not in nexts:
            nexts[idx, signature] = forecast(
                state, g.evidence(net, kernel, rec, obs), params
            )[2]
        st[name] = nexts[idx, signature]
    assert st[primary] is st["external"]
    for tab in (out, actlog):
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
        params = model.train(system, rng, rate)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        rows = [
            assess(system, rng, u, v, w, cut, params, rate, False)
            for (u, v, w), cut in zip(model.PATHS, cuts, strict=True)
        ]
        return rows, params


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return d.d.report(
        [trial(s, r) for s, r in zip(seeds, model.RATES, strict=True)], seeds, ARMS
    )


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
