"""Separate trust, cue restoration and outcome selection."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_clearibis as model
import torch

delta, gate = model.delta, model.gate
cell = delta.core.old
data, task, g, b, z, layer, law, live = (
    model.data,
    cell.task,
    cell.g,
    cell.b,
    cell.z,
    cell.layer,
    cell.law,
    cell.live,
)
d, fast, prev = live.d, live.fast, live.prev
SEEDS = range(122301001, 122301005)
ARMS = (
    "memory",
    "external",
    "matched",
    "folded",
    "twin",
    "raw",
    "adapter",
    "hard",
    "independent",
    "no_feedback",
    "fitted",
    "remove",
    "reverse",
    "output",
)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    _base, _head, _, net, rho, kernel, _ = system
    dev, obs, event, x, _cue, _, _plain, row, twin, inputs = tokens
    D, pre = reader
    inputs = model.cue(*inputs, params)
    first = g.evidence(net, kernel, event, obs)
    v1 = cell.posterior(net, event)
    initial = st.copy()
    prior, records, out, actlog, nexts = {}, {}, {}, {}, {}
    aux = fast.prepare(net)
    err = 0.0
    for name in arms:
        state = initial[name]
        i = id(state)
        if i not in prior:
            prior[i] = law.advance(state, first, params)
        p0, h, _, r = prior[i]
        if name in ("raw", "adapter", "remove"):
            j, tab, _ = prev.decide(
                system, tokens[:7], law.mix(p0, h), name, params["eps"], fixed, aux
            )
        elif name == "memory":
            memory = model.State(
                pre, delta.core.prepare(pre, event), p0, h, r, inputs, row, rho, params
            )
            j = event.j if fixed else b.t.choose(event, memory.score(dev.task, event))
        else:
            key = twin if name == "twin" else row
            mode = {
                "independent": "short",
                "hard": "base",
                "no_feedback": "always",
            }.get(name, "joint")
            bits = inputs
            if name == "reverse":
                bits = inputs * np.array([-1, 1, 1, 1])
            if name == "hard":
                bits = np.sign((x[:, -1] @ D).numpy())
            if name == "fitted":
                tab = live.predict(
                    law.mix(p0, law.trust(params, h, "fitted")), rho, bits, params, True
                )
            else:
                tab, _ = gate.reveal(
                    p0, h, r, bits, key.reshape(len(key), 8), rho, params, mode
                )
            if name == "folded":
                fastbank = delta.core.Channel(pre, delta.core.prepare(pre, event), tab)
                j = (
                    event.j
                    if fixed
                    else b.t.choose(event, fastbank.score(dev.task, event))
                )
            else:
                post = cell.direct(v1, tab)
                if fixed or name == "output":
                    j = event.j
                elif name == "matched":
                    code, ctx = fast.plan(post, dev.task, event, aux)
                    j = b.t.choose(event, fast.finish(code, ctx))
                else:
                    j = b.t.choose(event, cell.score(net, post, dev, event))
        actlog[name] = j
        sig = j.tobytes()
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = (rec, cell.posterior(net, rec))
        rec, v2 = records[sig]
        if name == "memory":
            miss = rec.z == 0
            memory.update(rec)
            out[name] = memory.answer().round(12)
        elif name == "folded":
            out[name] = fastbank.update(rec).round(12)
        else:
            out[name] = cell.answer(net, cell.direct(v2, tab)).round(12)
        if name in ("matched", "external", "folded"):
            assert np.array_equal(j, actlog["memory"])
            err = max(err, float(abs(out[name] - out["memory"]).max()))
            assert np.array_equal(out[name] >= 0, out["memory"] >= 0)
        if (i, sig) not in nexts:
            nexts[i, sig] = law.advance(
                state, g.evidence(net, kernel, rec, obs), params
            )[2]
        st[name] = nexts[i, sig]
    assert err < 1.0e-10
    return (*d.e.grade(dev, out, actlog, primary, err), miss)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = data.pressure(g.start(rng, dev), rng)
    x, _ = g.l.extended(rng, obs, 8)
    u = base.layer(x, 0)
    v = base.layer(u, 1)
    args, plain = g.a.layer_inputs(base, v)
    _, vec, row, signs, _ = model.representation(base, head, x)
    twin = model.representation(base, head, g.l.extended(rng, obs, 8)[0])[2]
    assert torch.equal(signs, (plain[:, -1] @ head).sign())
    return (
        dev,
        obs,
        event,
        v,
        (u[:, -1] @ d0).sign(),
        args,
        plain,
        row,
        twin,
        (vec.numpy(), x[:, -1, :4].numpy()),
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
    rows = [live.split(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = d.g.o.total(rows)
    total.update(
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    with torch.no_grad():
        params = gate.train(system, D, rng, rate)
        reader = (D, delta.core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([3, 7, 11, 15] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(data.paths(True), cuts, strict=True):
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
        *(trial(s, r) for s, r in zip(seeds, data.RATES, strict=True)), strict=True
    )
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
