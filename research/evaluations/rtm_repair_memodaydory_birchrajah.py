"""Compare closed-loop paired tool answers under return or persistent change."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_cinnamondove as d
import rtm_repair_memodaydory_garnetweaver as learn
import torch

m, gen, fit = learn.m, learn.gen, learn.fit
choose, paired, b, g, c, z, N = d.choose, d.paired, d.b, d.g, d.c, d.z, d.N
SEEDS = range(103901001, 103901005)
ARMS = (
    "memory",
    "external",
    "raw",
    "adapter",
    "calibrated",
    "tree",
    "eleven",
    "no_feedback",
    "fixedkey",
    "rotated",
    "fixed",
    "hard",
    "reverse",
    "remove",
    "output",
)


def channel(system, tokens, p, name, params, pre):
    _, obs, _, x, cue, args, plain = tokens
    base, head, _, _, rho, k, _ = system
    bits = cue.numpy()
    if name in ("raw", "calibrated"):
        tab = fit.t.tables(k, p @ gen.P, obs)
        return (tab if name == "raw" else fit.scaled(tab, params["tab"])), 0.0
    if name in ("adapter", "tree"):
        tab = fit.t.tree(p @ gen.P @ k[15].T, bits)
        return (tab if name == "adapter" else fit.scaled(tab, params["tree"])), 0.0
    if name == "remove":
        return np.full((len(p), 16), 1 / 16), 0.0
    if name == "eleven":
        return m.read(m.features(p, rho, 11), obs), 0.0
    feat = m.features(p, rho)
    if name == "reverse":
        feat[:, :, 1] *= -1
    val = b.vec(feat)
    gain, key = params["key"]
    if name in ("no_feedback", "output"):
        return m.read(feat, bits), 0.0
    s, _, reads = pre
    last, y, *_ = learn.route.tail(
        args, s, val, gain, name == "external", learn.offset(val, key, name)
    )
    logits = fit.a.replay(base, x, torch.stack([*reads, last], 1)) @ head
    error = float(abs(logits - plain @ head).max())
    assert error < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
    return m.read(y.numpy(), bits), error


def block(
    system, tokens, st, p, anchor, params, arms=ARMS, primary="memory", reader=channel
):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = gen.evidence(net, kernel, event, obs)
    pre = fit.memory.prefix(tokens[5])
    out, act, errors = {}, {}, []
    for name in arms:
        pair = learn.rates.FIX if name == "fixed" else params["pair"]
        weights, _ = learn.rates.scan(st[name], p, first, pair)
        if name == "hard":
            weights = learn.rates.hard(weights)
        tab, error = reader(system, tokens, weights, name, params, pre)
        errors.append(error)
        j = event.j if name == "output" else choose(net, event, dev, tab)
        record = z.execute(dev, event, j)
        out[name] = b.decode(net, record, tab).round(12)
        act[name] = j
        if name != "remove":
            joint = gen.evidence(net, kernel, record, obs)
            _, st[name] = learn.rates.scan(st[name], p, joint, pair)
    assert np.array_equal(st[primary], st["external"])
    return grade(dev, out, act, primary, max(errors))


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
    anchor = learn.rates.reset(p, params["pair"][1])
    st = dict.fromkeys(arms, p)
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
