"""Choose the real second action from the first write, answer from the next write."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_wildredpoll as cell
import torch

data, task, g, b, z, layer, law, live = (
    cell.data,
    cell.task,
    cell.g,
    cell.b,
    cell.z,
    cell.layer,
    cell.law,
    cell.live,
)
d, fast, prev = live.d, live.fast, live.prev
SEEDS = range(119501001, 119501005)
ARMS = (
    "memory",
    "external",
    "matched",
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


def belief(table, errors):
    return data.mix(table, errors)


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    base, head, _, net, rho, kernel, _ = system
    dev, obs, event, x, _cue, _, plain = tokens
    D, maps = reader
    v0 = (x[:, -1] @ D).numpy()
    first = g.evidence(net, kernel, event, obs)
    v1 = cell.posterior(net, event)
    risk = data.estimate(v0, params)
    initial = st.copy()
    prior, records, out, actlog, nexts = {}, {}, {}, {}, {}
    aux = fast.prepare(net)
    err = 0.0
    for name in arms:
        state = initial[name]
        i = id(state)
        if i not in prior:
            prior[i] = law.advance(state, first, params)
        p0, h = prior[i][:2]
        selector = (
            "fitted"
            if name == "fitted"
            else "one"
            if name == "no_feedback"
            else "adaptive"
        )
        weights = law.mix(p0, law.trust(params, h, selector))
        if name in ("raw", "adapter", "remove"):
            j, tab, _ = prev.decide(
                system, tokens, weights, name, params["eps"], fixed, aux
            )
        else:
            bits = v0 if name != "reverse" else v0 * np.array([-1, 1, 1, 1])
            hard = live.predict(weights, rho, bits, params, True)
            tab = (
                hard
                if name == "hard"
                else belief(hard, risk[int(name != "independent")])
            )
            if name == "memory":
                clean, q, u = cell.project(base, x, maps)
                memory, post, mass = cell.init(clean, q, tab, v1)
                before = cell.read(base, x, u, q, memory) @ head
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
            post, _ = memory.update(v2, tab, mass)
            after = cell.read(base, x, u, q, memory) @ head
            ref = plain[:, -1] @ head
            for y in (before, after):
                assert torch.equal(y.sign(), ref.sign())
                err = max(err, float(abs(y - ref).max()))
            memory.undo()
            assert np.array_equal(memory.s, clean.numpy())
        else:
            post = cell.direct(v2, tab)
        out[name] = cell.answer(net, post).round(12)
        if (i, sig) not in nexts:
            nexts[i, sig] = law.advance(
                state, g.evidence(net, kernel, rec, obs), params
            )[2]
        st[name] = nexts[i, sig]
    assert err < 1.0e-10
    return (*d.e.grade(dev, out, actlog, primary, err), miss)


def batch(system, rng, mode, rate):
    dev, obs, event, *rest = layer.batch(system, rng, mode, rate)
    return dev, obs, data.pressure(event, rng), *rest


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
        params = data.train(system, D, rng, rate)
        reader = (D, cell.last.compile_maps(*system[:2]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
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
