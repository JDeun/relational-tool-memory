"""Closed loop with no access to hypothetical outcomes or the switch labels."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_blackcrane as route
import rtm_repair_memodaydory_cinnamondove as d
import torch

gen, learn, fit = route.gen, route.learn, route.fit
choose, paired, b, g, c, z, N = d.choose, d.paired, d.b, d.g, d.c, d.z, d.N
SEEDS = range(107301001, 107301005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "no_feedback",
    "fixed",
    "stay",
    "no_return",
    "single",
    "remove",
    "reverse",
    "output",
)


def pair(name, params):
    return {
        "single": params["single"],
        "fixed": (0.25, 0.5),
        "stay": (0.0, 0.0),
        "no_return": (params["pair"][0], 0.0),
    }.get(name, params["pair"])


def act(system, tokens, p, name, pre):
    dev, obs, event, x, cue, args, plain = tokens
    base, head, _, net, rho, k, _ = system
    bits = cue.numpy()
    if name in ("memory", "external"):
        a = gen.signed(p, rho, bits)
        if name == "external":
            j, ctx = route.intervene(net, dev.task, event, a)
            return j, ctx, None, 0.0
        reads, j, ctx, _, _ = route.circuit(args, a, net, dev.task, event, pre)
        logits = fit.a.replay(base, x, reads) @ head
        error = float(abs(logits - plain @ head).max())
        assert error < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
        return j, ctx, None, error
    if name == "adapter":
        tab = fit.t.tree(p @ gen.P @ k[15].T, bits)
    elif name == "remove":
        tab = np.full((len(p), 16), 1 / 16)
    elif name in ("no_feedback", "output", "reverse"):
        if name == "reverse":
            bits = bits * np.array([-1, 1, 1, 1])
        tab = route.full(gen.signed(p, rho, bits)) / 16
    else:
        tab = fit.t.tables(k, p @ gen.P, obs)
    return (
        (event.j if name == "output" else choose(net, event, dev, tab)),
        None,
        tab,
        0.0,
    )


def block(system, tokens, st, p, anchor, params, arms=ARMS, primary="memory"):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = gen.evidence(net, kernel, event, obs)
    pre = fit.memory.prefix(tokens[5])
    out, actlog, errors = {}, {}, []
    for name in arms:
        rate = pair(name, params)
        weights = learn.prior(st[name], first, rate)
        j, ctx, tab, error = act(system, tokens, weights, name, pre)
        errors.append(error)
        record = z.execute(dev, event, j)
        if ctx is not None:
            out[name] = route.finish(net, dev.task, record, ctx)[0]
        else:
            out[name] = b.decode(net, record, tab).round(12)
        actlog[name] = j
        joint = gen.evidence(net, kernel, record, obs)
        st[name] = learn.update(st[name], joint, rate)[0]
    for k in ("external", "no_feedback"):
        assert np.array_equal(st[primary], st[k]) and np.array_equal(
            actlog[primary], actlog[k]
        )
        assert np.array_equal(
            c.take(out[primary], dev.task) >= 0, c.take(out[k], dev.task) >= 0
        )
    return grade(dev, out, actlog, primary, max(errors))


def grade(dev, out, act, primary, error):
    row = g.o.compare(dev, out, act, primary)
    truth, side, seen = c.query(dev, dev.task)
    good = {
        k: c.infer(c.take(val, dev.task), side, seen) == truth for k, val in out.items()
    }
    return (
        row,
        good,
        dev.task,
        act,
        error,
        {k: (act[k], c.take(val, dev.task) >= 0) for k, val in out.items()},
    )


def splice(first, last, cut, arms, primary):
    def link(a, b):
        return np.concatenate((a[cut:], b[:cut]))

    q = link(first[2], last[2])
    ok = {name: link(first[1][name], last[1][name]) for name in arms}
    act = {name: link(first[3][name], last[3][name]) for name in arms}
    assert paired.grade(first[1], first[2]) == first[0]["scores"]
    a = ok[primary].all(-1)

    def changes(v):
        z = v.all(-1)
        return [
            [int(((q == j) & a & ~z).sum()), int(((q == j) & ~a & z).sum())]
            for j in range(3)
        ]

    return {
        "revision": {k: changes(v) for k, v in ok.items()},
        "scores": paired.grade(ok, q),
        "diff": {k: int((v != act[primary]).sum()) for k, v in act.items()},
        "parts": {n: v.all(-1).sum(-1).tolist() for n, v in ok.items()},
    }


def assess(
    system, rng, u, shift, cut, params, arms=ARMS, primary="memory", executor=block
):
    net, _, k, wires = system[3:]
    old, g0 = gen.history(rng, wires, u)
    p = gen.prior(net, k, old, g0)
    anchor = None
    st = {n: learn.reset(p, 22 if n == "single" else 35) for n in arms}
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary)

    prefix = [
        step(st, gen.batch(system, rng, mode))
        for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = gen.batch(system, rng, m)
        stay = gen.batch(system, other, shift)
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


def trial(seed, calibrate=learn.calibrate, arms=ARMS, primary="memory", executor=block):
    rng = np.random.default_rng(seed)
    system = gen.setup(seed, rng)
    with torch.no_grad():
        params = calibrate(system, rng)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        return [
            assess(system, rng, u, v, cut, params, arms, primary, executor)
            for (u, v), cut in zip(gen.PATHS, cuts, strict=True)
        ], params


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return d.report([trial(seed) for seed in seeds], seeds, ARMS)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
