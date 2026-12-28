"""Gate only on updates from preceding devices, score a fixed window after a hidden fork."""

import copy
import json

import numpy as np
import rtm_repair_memodaydory_opalswift as fast
import torch

o, t, r = fast.o, fast.t, fast.r
b, c, h, z, g = t.b, t.c, t.h, t.z, t.g
priors, settle, batch = r.priors, r.settle, t.batch
N = 16
SEEDS = range(99501001, 99501005)
ARMS = (
    "gate",
    "external",
    "raw",
    "sign",
    "adapter",
    "table",
    "always",
    "output",
    "remove",
    "reverse",
)


def changed(weights):
    mean = weights @ b.f.R
    return np.abs(np.diff(mean, axis=0, prepend=mean[:1])) >= 0.1


def channel(system, tokens, weights, name):
    if name in ("raw", "sign", "adapter", "remove", "table"):
        return o.channel(system, tokens, weights, name)
    _, _, _, x, cue, args, plain = tokens
    base, head, _, _, rho, k, _ = system
    if name == "reverse":
        weights = weights[:, ::-1]
    tab = t.tables(k, weights, cue.numpy().astype(int))
    rel = b.vec(rho * (weights @ b.f.R))
    reads, amp, _ = fast.terminal(args, rel, name == "external")
    logits = t.a.replay(base, x, reads) @ head
    err = float((logits - plain @ head).abs().max())
    assert err < 1e-10 and torch.equal(logits.sign(), (plain @ head).sign())
    before = (rel * cue).numpy()
    value = (amp * cue).numpy()
    if name != "always":
        value = np.where(changed(weights), value, before)
    return o.tilt(tab, before, value), err


def block(system, tokens, st, p, anchor, arms=ARMS, prior_fn=priors, primary="gate"):
    v, obs, event = tokens[:3]
    net, _, kernel = system[3:6]
    first = b.e.likelihood(net, kernel, event, obs)
    out, act, errors = {}, {}, []
    for name in arms:
        weights = prior_fn(name, st[name], p, first, anchor)
        if name == primary:
            accepted = changed(weights)
        tab, err = channel(system, tokens, weights, name)
        errors.append(err)
        j = event.j if name == "output" else b.actions(net, event, v, tab)
        record = z.execute(v, event, j)
        out[name] = b.decode(net, record, tab)
        act[name] = j
        if name not in ("remove", "past"):
            joint = b.e.likelihood(net, kernel, record, obs)
            st[name] = settle(name, st[name], joint, anchor)
    assert np.array_equal(st[primary], st["external"])
    row = g.o.compare(v, out, act, primary)
    truth, side, seen = c.query(v, v.task)
    good = {
        k: c.infer(c.take(val, v.task), side, seen) == truth for k, val in out.items()
    }
    return (
        row,
        good,
        v.task,
        accepted,
        max(errors),
        {k: (act[k], c.take(val, v.task) >= 0) for k, val in out.items()},
    )


def grade(ok, q):
    base = ok["adapter"].all(-1)

    def score(x):
        y = x.all(-1)
        plus = y & ~base
        minus = base & ~y
        masks = [x[:, :, 0], x[:, :, 1], y, plus, minus] + [
            a & (q == i) for a in (y, plus, minus) for i in range(3)
        ]
        return [int(a.sum()) for a in masks]

    return {k: score(v) for k, v in ok.items()}


def splice(first, last, cut):
    def link(a, b):
        return np.concatenate((a[cut:], b[:cut]))

    q = link(first[2], last[2])
    ok = {name: link(first[1][name], last[1][name]) for name in ARMS}
    assert grade(first[1], first[2]) == first[0]["scores"]
    return {
        "scores": grade(ok, q),
        "accepted": int(link(first[3], last[3]).sum()),
        "parts": {n: v.all(-1).sum(-1).tolist() for n, v in ok.items()},
    }


def assess(system, rng, u, shift, cut):
    net, _, k, wires = system[3:]
    old, g0 = t.history(rng, wires, u)
    p = b.s.trust(net, k, old, g0)
    anchor = g.reset(p)
    st = dict.fromkeys(ARMS, p)
    stable, duration = rng.integers(1, 4, 2).tolist()

    def step(state, tokens):
        return block(system, tokens, state, p, anchor)

    prefix = [
        step(st, batch(system, rng, mode)) for mode in [u] * stable + [shift] * duration
    ]
    states = [st.copy(), st.copy()]
    groups = []
    for m in [np.where(np.arange(N) < cut, shift, u), u]:
        other = copy.deepcopy(rng)
        after = batch(system, rng, m)
        stay = batch(system, other, shift)
        assert rng.bit_generator.state == other.bit_generator.state
        groups.extend([step(states[0], after), step(states[1], stay)])
    for name in ARMS:
        for x, y in zip(groups[0][-1][name], groups[1][-1][name], strict=True):
            assert np.array_equal(x[:cut], y[:cut])
    rows = [splice(groups[i], groups[i + 2], cut) for i in range(2)]
    total = g.o.total(rows)
    total.update(cut=int(cut), error=max(p[4] for p in prefix + groups))
    return total


def trial(seed):
    rng = np.random.default_rng(seed)
    system = t.setup(seed, rng)
    cuts = rng.permutation([4, 8, 12] * 4)
    with torch.no_grad():
        return [
            assess(system, rng, u, v, cut)
            for (u, v), cut in zip(t.PATHS, cuts, strict=True)
        ]


def intervals(rows, rng):
    idx = rng.integers(4, size=(10000, 4, 1))
    col = rng.integers(12, size=(10000, 1, 12))

    def diff(k):
        d = np.array(
            [[p["scores"]["gate"][2] - p["scores"][k][2] for p in a] for a in rows]
        )
        return [
            d.sum(1).tolist(),
            np.quantile(d[idx, col].mean((1, 2)) * 100 / 128, [0.025, 0.975]).tolist(),
        ]

    return {k: diff(k) for k in ARMS}


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    out = h.report([trial(seed) for seed in seeds], seeds, "gate", 2 * N)
    out["intervals"] = intervals(out["rows"], np.random.default_rng(seeds[0] + 50000))
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
