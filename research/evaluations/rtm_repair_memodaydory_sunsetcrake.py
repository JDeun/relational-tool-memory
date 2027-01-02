"""Matched histories fork into shared versus chosen tool actions."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_paleauk as layer
import rtm_repair_memodaydory_quietwren as e
import torch

gen, learn, route, fit = layer.g, layer.g, layer.key, e.fit
paired, b, g, c, z, N, d = e.paired, e.b, e.g, e.c, e.z, e.N, e.d
SEEDS = range(113301001, 113301005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "matched",
    "recycle",
    "no_feedback",
    "flip",
    "previous",
    "remove",
    "reverse",
    "output",
)


def act(system, tokens, p, name, eps, fixed):
    dev, obs, event, x, cue, args, plain = tokens
    base, head, _, net, rho, k, _ = system
    bits = cue.numpy()
    err = 0.0
    live = None
    if name == "adapter":
        tab = (1 - eps) * fit.t.tree(p @ gen.P @ k[15].T, bits) + eps / 16
    elif name == "remove":
        tab = np.full((len(p), 16), 1 / 16)
    elif name == "raw":
        tab = (1 - eps) * fit.t.tables(k, p @ gen.P, obs) + eps / 16
    else:
        if name == "reverse":
            bits = bits * np.array([-1, 1, 1, 1])
        a = gen.signed(p, rho, bits)
        t, L = layer.normalized(net, event, a, eps)
        if name == "memory":
            reads, live, backup = layer.circuit(args, t)
            logits = fit.a.replay(base, x, reads) @ head
            err = float(abs(logits - plain @ head).max())
            assert err < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
            t = layer.read(live, args[0][:, 7])
        if name == "no_feedback":
            t = np.full_like(t, 1 - eps)
        if name == "flip":
            t = 1 - t
        if name == "recycle":
            L = route.full(a)
        if name == "matched":
            L, t = route.full(a), np.full_like(t, 1 - eps)
        tab = layer.mix(t, L)
        if name == "previous":
            tab = route.full(route.external(net, event, a, args, eps)[0]) / 16
    j = event.j if fixed or name == "output" else route.choose(net, event, dev, tab)
    rec = z.execute(dev, event, j)
    if live is not None:
        tab = layer.mix(layer.read(live, args[0][:, 7]), L)
        layer.replace(live, args[0][:, 7], backup)
    return j, rec, b.decode(net, rec, tab).round(12), err


def block(system, tokens, st, p, anchor, params, arms, primary, fixed=False):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = gen.evidence(net, kernel, event, obs)
    out, actlog, errors = {}, {}, []
    for name in arms:
        weights = e.scan(st[name], first, name, params)[0]
        j, record, out[name], error = act(
            system, tokens, weights, name, params["eps"], fixed
        )
        errors.append(error)
        actlog[name] = j
        joint = gen.evidence(net, kernel, record, obs)
        st[name] = e.scan(st[name], joint, name, params)[1]
    assert np.array_equal(st[primary], st["external"]) and np.array_equal(
        actlog[primary], actlog["external"]
    )
    assert np.array_equal(out[primary], out["external"])
    return e.grade(dev, out, actlog, primary, max(errors))


splice = e.splice


def assess(
    system,
    rng,
    u,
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
    st = {n: learn.reset(p, 35) for n in arms}
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary, fixed)

    prefix = [
        step(st, layer.batch(system, rng, mode, rate))
        for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = layer.batch(system, rng, m, rate)
        stay = layer.batch(system, other, shift, rate)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    for name in arms:
        for x, y in zip(groups[0][-1][name], groups[1][-1][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [splice(groups[i], groups[i + 2], cut, arms, primary) for i in range(2)]
    total = g.o.total(rows)
    total.update(
        cut=int(cut),
        error=max(p[4] for p in prefix + groups),
        timing=[stable, duration],
    )
    return total


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = layer.calibrate(system, rng, rate)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        picked = []
        same = []
        for (u, v), cut in zip(layer.data.PATHS, cuts, strict=True):
            other = copy.deepcopy(rng)
            picked.append(assess(system, rng, u, v, cut, params, rate, False))
            same.append(assess(system, other, u, v, cut, params, rate, True))
            assert rng.bit_generator.state == other.bit_generator.state
        return (picked, params), (same, params)


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    a, b = zip(
        *(trial(s, r) for s, r in zip(seeds, layer.data.RATES, strict=True)),
        strict=True,
    )
    out = d.report(a, seeds, ARMS)
    out["shared"] = d.report(b, seeds, ARMS)
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
