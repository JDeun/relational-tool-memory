"""Paired exact answers, causal choices and fixed unseen test windows."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_claretprion as fit
import rtm_repair_memodaydory_quartzprion as paired
import rtm_repair_memodaydory_rustmartin as util
import torch

b, c, h, z, t = fit.b, fit.c, fit.h, fit.z, fit.t
g = t.g
N = fit.N
SEEDS = range(100501001, 100501005)
ARMS = (
    "memory",
    "external",
    "raw",
    "calibrated",
    "table",
    "sign",
    "adapter",
    "tree",
    "simple",
    "no_feedback",
    "single",
    "remove",
    "reverse",
    "transplant",
    "output",
)


def choose(net, event, dev, table):
    post = b.d.norm(b.e.posterior(net, event)[1] * table[:, b.d.U])
    return b.t.choose(event, util.contraction(post, dev.task, net, event, False)[0])


def channel(system, tokens, weights, name, params, pre):
    _, obs, _, x, cue, args, plain = tokens
    base, head, _, _, rho, k, _ = system
    bits = cue.numpy()
    if name in ("raw", "table", "calibrated"):
        tab = t.tables(k, weights, bits.astype(int) if name == "table" else obs)
        return (fit.scaled(tab, params["tab"]) if name == "calibrated" else tab), 0.0
    if name in ("adapter", "tree"):
        tab = t.tree(weights @ k[15].T, bits)
        return (fit.scaled(tab, params["adapter"]) if name == "tree" else tab), 0.0
    if name == "remove":
        return np.full((len(x), 16), 1 / 16), 0.0
    if name == "sign":
        return b.probs(bits * rho * (weights @ b.f.R)), 0.0
    feat, u = fit.features(weights[:, ::-1] if name == "reverse" else weights, rho)
    if name == "simple":
        return fit.analytic(feat, u, bits, params["simple"]), 0.0
    alpha, gamma, lam = params["memory"]
    if name == "single":
        gamma = 0.0
    if name == "no_feedback":
        lam = 0.0
    val = fit.write(feat, (alpha, gamma))
    if name == "transplant":
        val = np.roll(val, 1, axis=1)
    s, n, reads = pre
    direct = name == "external"
    T, ref = (s, b.vec(val)) if direct else fit.memory.inject(s, n, b.vec(val))
    last, y, _, _ = fit.memory.tail(args, T, n, ref, lam, direct)
    logits = t.a.replay(base, x, torch.stack([*reads, last], 1)) @ head
    error = float(abs(logits - plain @ head).max())
    assert error < 1.0e-10 and torch.equal(logits.sign(), (plain @ head).sign())
    return fit.read(y.numpy(), bits), error


def block(
    system, tokens, st, p, anchor, params, arms=ARMS, primary="memory", reader=channel
):
    dev, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = b.e.likelihood(net, kernel, event, obs)
    pre = fit.memory.prefix(tokens[5])
    out, act, errors = {}, {}, []
    for name in arms:
        weights = fit.pool.priors("group", st[name], p, first, anchor)
        tab, error = reader(system, tokens, weights, name, params, pre)
        errors.append(error)
        j = event.j if name == "output" else choose(net, event, dev, tab)
        record = z.execute(dev, event, j)
        out[name] = b.decode(net, record, tab)
        act[name] = j
        if name != "remove":
            joint = b.e.likelihood(net, kernel, record, obs)
            st[name] = fit.pool.settle("group", st[name], joint, anchor)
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
    return {
        "scores": paired.grade(ok, q),
        "diff": {k: int((v != act[primary]).sum()) for k, v in act.items()},
        "parts": {n: v.all(-1).sum(-1).tolist() for n, v in ok.items()},
    }


def assess(
    system, rng, u, shift, cut, params, arms=ARMS, primary="memory", executor=block
):
    net, _, k, wires = system[3:]
    old, g0 = fit.history(rng, wires, u)
    p = b.s.trust(net, k, old, g0)
    anchor = g.reset(p)
    st = dict.fromkeys(arms, p)
    stable, duration = rng.integers(1, 3, 2).tolist()

    def step(state, tokens):
        return executor(system, tokens, state, p, anchor, params, arms, primary)

    prefix = [
        step(st, fit.batch(system, rng, mode))
        for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = fit.batch(system, rng, m)
        stay = fit.batch(system, other, shift)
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


def trial(seed, calibrate=fit.calibrate, arms=ARMS, primary="memory", executor=block):
    rng = np.random.default_rng(seed)
    system = fit.setup(seed, rng)
    with torch.no_grad():
        params = calibrate(system, rng)
        cuts = rng.permutation([2, 6, 10, 14] * 3)
        return [
            assess(system, rng, u, v, cut, params, arms, primary, executor)
            for (u, v), cut in zip(fit.PATHS, cuts, strict=True)
        ], params


def intervals(rows, rng, arms, primary):
    idx = rng.integers(4, size=(10000, 4, 1))
    col = rng.integers(12, size=(10000, 1, 12))

    def diff(k):
        d = np.array(
            [[p["scores"][primary][2] - p["scores"][k][2] for p in a] for a in rows]
        )
        return [
            d.sum(1).tolist(),
            np.quantile(d[idx, col].mean((1, 2)) * 100 / 128, [0.025, 0.975]).tolist(),
        ]

    return {k: diff(k) for k in arms}


def report(pairs, seeds, arms=ARMS, primary="memory"):
    rows, params = zip(*pairs, strict=True)
    out = h.report(rows, seeds, primary, 2 * N)
    out["params"] = params
    out["intervals"] = intervals(
        rows, np.random.default_rng(seeds[0] + 50000), arms, primary
    )
    return out


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return report([trial(seed) for seed in seeds], seeds)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
