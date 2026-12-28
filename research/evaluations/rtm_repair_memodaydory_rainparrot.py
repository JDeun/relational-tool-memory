"""Change a layer from earlier observed forecast residuals and decouple action from readout."""

import copy
import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_peachplover as layer3
import torch

world, model, core, e = layer3.world, layer3.model, layer3.core, layer3.e
d, cell, g, law, b, z, layer, live = e.d, e.cell, e.g, e.law, e.b, e.z, e.layer, e.live
SEEDS = range(123701001, 123701005)
ARMS = (
    "memory",
    "external",
    "full",
    "raw",
    "adapter",
    "old",
    "both",
    "erase",
    "remove",
    "reverse",
    "answer",
    "act",
    "output",
)


class State(model.delta.State):
    def __init__(self, pre, view, y):
        self.pre = pre
        self.mass, self.q = view
        self.s = np.empty((len(y), 4, 3, 2))
        self.s[:, :, 0] = y.reshape(-1, 4, 2)
        self.done = False

    def install(self, t):
        if self.done:
            raise ValueError("response already used")
        self.write(core.norm(self.mass * t))


def plan(mode, system, par, pre, view, p, h, a, trace, f):
    cue, y, s, q = f
    rho, k = system[4:6]
    state = None
    if mode == "raw":
        tab = model.data.task.table(system[3], k, law.mix(p, h), cue, par)
        return tab, tab, None, None
    if mode == "adapter":
        tab = (1 - par["eps"]) * g.fit.t.tree(law.mix(p, h) @ g.P @ k[15].T, cue) + par[
            "eps"
        ] / 16
        return tab, tab, None, None
    uniform = np.full((len(p), 16), 1 / 16)
    if mode == "remove":
        return uniform, uniform, None, None
    if mode == "reverse":
        cue = cue * np.array([-1, 1, 1, 1])
    tab = live.predict(p, rho, cue, par, True)
    row = y.reshape(len(p), 8)
    if mode == "old":
        trust = e.gate.trust(p, h, a, row, par)
        mixed = world.blend(tab, trust)
        return mixed, mixed, None, None
    if mode == "memory":
        state = State(pre, view, layer3.inject(s, q, trace, par))
        row = state.s[:, :, 0].reshape(len(p), 8)
    elif mode != "erase":
        row = row + par["unit"] * layer3.offset(trace, par)
    c = layer3.conf(p, h, row, par)
    use = layer3.choose(c, par)
    if mode == "both":
        use = c
    action = uniform if mode == "answer" else world.blend(tab, use)
    answer = uniform if mode == "act" else world.blend(tab, c)
    if state is not None:
        state.install(action)
    return action, answer, state, tab


def step(pre, view, table, state):
    if state is not None:
        return state
    return core.Channel(pre, view, table)


def update(pre, view, answer, state, rec):
    if state is None:
        return core.Channel(pre, view, answer).update(rec)
    state.install(answer)
    state.update(rec)
    return state.answer()


def block(system, tokens, st, p, anchor, params, arms, primary, fixed, reader):
    _, _, _, net, _rho, k, _ = system
    dev, obs, event, x, adapt, row, vec, s, q = tokens
    _D, pre = reader
    inputs = model.cue(vec, x, params)
    assert np.array_equal(inputs, obs)
    view = core.prepare(pre, event)
    first = g.evidence(net, k, event, obs)
    prior, records, out, actlog, nexts = {}, {}, {}, {}, {}
    err = 0.0
    for name in arms:
        ctx, trace = st[name]
        i = id(ctx)
        if i not in prior:
            prior[i] = law.advance(ctx, first, params)
        p, h, _, a = prior[i]
        cue = adapt if name == "adapter" else obs if name == "raw" else inputs
        f = cue, row, s, q
        action, answer, state, tab = plan(
            name, system, params, pre, view, p, h, a, trace, f
        )
        if fixed or name == "output":
            j = event.j
        elif name == "full":
            post = cell.direct(cell.posterior(net, event), action)
            j = b.t.choose(event, cell.score(net, post, dev, event))
        else:
            j = b.t.choose(event, step(pre, view, action, state).score(dev.task, event))
        actlog[name] = j
        sig = j.tobytes()
        probs = None if tab is None else world.forecast(pre, view, tab, event, j)
        if sig not in records:
            rec = z.execute(dev, event, j)
            records[sig] = rec, g.evidence(net, k, rec, obs)
        rec, like = records[sig]
        if name == "memory":
            miss = rec.z == 0
        if name == "full":
            val = cell.answer(net, cell.direct(cell.posterior(net, rec), answer))
        else:
            val = update(pre, view, answer, state, rec)
        out[name] = val.round(12)
        if name in ("external", "full"):
            assert np.array_equal(j, actlog["memory"])
            err = max(err, float(abs(out[name] - out["memory"]).max()))
            assert np.array_equal(out[name] >= 0, out["memory"] >= 0)
        if (i, sig) not in nexts:
            nexts[i, sig] = law.advance(ctx, like, params)[2]
        st[name] = (
            nexts[i, sig],
            trace if probs is None else layer3.carry(trace, probs, rec),
        )
    assert err < 1.0e-10
    return (*d.e.grade(dev, out, actlog, primary, err), miss)


def batch(system, rng, mode, rate):
    base, head, d0, _, _, _, wires = system
    dev, obs = layer.data.draw(rng, wires, mode, rate)
    event = world.pressure(g.start(rng, dev), rng)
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
    arms=ARMS,
    primary="memory",
    executor=block,
):
    net, _, k, wires = system[3:]
    old, g0 = layer.history(rng, wires, u, rate)
    p = layer.start(net, k, old, g0, params)
    anchor = None
    start = ((g.reset(p, 35), 0.5), np.zeros(8))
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
        params = layer3.train(system, D, rng, rate)
        reader = (D, core.setup(system[3]))
        run = partial(block, reader=reader)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        picked = []
        same = []
        for (u, v, w), cut in zip(world.paths(True), cuts, strict=True):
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
        *(trial(s, r) for s, r in zip(seeds, world.RATES, strict=True)), strict=True
    )
    out = d.d.report(a, seeds, ARMS)
    out["shared"] = d.d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
