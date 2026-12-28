"""Fused read and update kernels with an independent row-by-row reference."""

import json

import numpy as np
import rtm_repair_memodaydory_gorsefinch as e
import rtm_repair_memodaydory_heathlinnet as h
import rtm_repair_memodaydory_moonwren as prev
import torch

g, z, core, m, t, live, c = h.g, h.z, h.core, h.m, h.t, h.live, h.c
likelihood, norm, slots, commit, ranks = (
    h.likelihood,
    h.norm,
    h.slots,
    h.commit,
    h.ranks,
)
B, Q = h.B, h.P
SEEDS = range(134701001, 134701005)
RATES = (0.025, 0.105, 0.175, 0.255)
PAIRS = ("ee", "eh", "he", "hh")


def paths():
    return [(23 + i, 23 + (i + 2) % 12, 23 + (i + 9) % 12) for i in range(12)]


def pressure(event, rng):
    return event._replace(due=event.due * rng.choice([0.45, 0.68, 0.94], len(event.i)))


def draw(rng, wires, path, rate, shared, rand=None):
    u, v, t = path
    past, notes = m.layer.history(rng, wires, u, rate)
    blocks = []
    for mode in (u, v, t, u):
        if rand is not None:
            mode = rand.integers(23, 35, 16)
        dev, obs = m.layer.data.draw(rng, wires, mode, rate)
        event = pressure(g.start(rng, dev), rng)
        x, y = g.l.extended(rng, obs, 8)
        if not blocks:
            prefix = x[:1, :7].clone()
        if shared:
            x[:, :7] = prefix
        future = m.b.vec(rng.uniform(-1, 1, (len(x), 8, 8)))
        blocks.append((dev, obs, event, x, y, future))
    return past, notes, blocks


def read(parts, w, x, route, with_key=True):
    d, u = route
    p = h.pack(parts)
    weights = w[1:].copy()
    if len(p) == 2:
        weights[1] += weights[2]
    weights = weights[: len(p)]
    a = x.prod(0)
    mu = x @ p.T
    ax = a / x if np.all(x > 0) else h.omit(x)
    if d == "e" or (with_key and u == "e"):
        m0 = mu.prod(0)
    if d == "h" or (with_key and u == "h"):
        terms = B * x[:, None, :] + (1 - B) * mu[:, :, None]
        ch = terms.prod(0)
    if d == "h":
        s = ch / terms if np.all(terms > 0) else h.omit(terms)
        avg = (s * p).sum(2)
        y = Q * ((B * s + (1 - B) * avg[:, :, None]) * (weights[:, None] * p)).sum(1)
        y += (1 - Q) * ax * (weights @ p)
    else:
        mi = m0 / mu if np.all(mu > 0) else h.omit(mu)
        y = (7 / 12) * ((mi * weights) @ p)
        y += (5 / 12) * ax * (weights @ p)
    y[:, 22] += w[0] * ax[:, 22]
    if not with_key:
        return norm(y), None
    zu = (
        Q * (ch * p).sum(1) + (1 - Q) * (p @ a)
        if u == "h"
        else (7 * m0 + 5 * (p @ a)) / 12
    )
    return norm(y), h.unpack(p, zu, a)


def proof(parts, x, u):
    return h.evidence(parts, x) if u == "h" else e.evidence(parts, x)


def reference(parts, w, x, route):
    d, u = route
    p = np.stack(parts)
    y, _zl, _ = (h if d == "h" else e).literal(p, w, x)
    _, zu, _ = (h if u == "h" else e).literal(p, w, x)
    return y, zu


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    system, D = live.prepare(seed, rng)
    net, rho, k, wires = system[3:]
    par = c.train(system, D, np.random.default_rng(seed + 30000), rate)
    pre = core.setup(net)
    rand = np.random.default_rng(seed + 20000)
    sr = np.random.default_rng(seed + 10000)
    rows = []
    for split in (False, True):
        err = 0.0
        count = np.zeros(10, int)
        for path in paths():
            past, notes, blocks = draw(
                rng, wires, path, rate, False, rand if split else None
            )
            ctx = c.start(t.posterior(g.evidence(net, k, past, notes), par))
            pi = w = np.ones(4) / 4
            for dev, cue, ev, *_ in blocks:
                L = likelihood(g.evidence(net, k, ev, cue), par)
                parts = slots(ctx)
                p = np.stack(parts)
                inputs = [read(parts, w, L, route) for route in PAIRS]
                rank = ranks(sr)
                act = []
                banks = []
                keys = []
                for code, (a, first) in zip(PAIRS, inputs, strict=True):
                    key = prev.anticipate(w, first)
                    keys.append(key)
                    assert not prev.contradict(key, first, w)
                    tab = live.predict(a, rho, cue, par, True)
                    bank = core.Channel(pre, core.prepare(pre, ev), tab)
                    act.append(prev.request(bank, dev, ev, rank))
                    banks.append(bank)
                rec = z.execute(dev, ev, act[3])
                ans = np.stack([b.update(rec).round(12) >= 0 for b in banks])
                like = g.evidence(net, k, rec, cue)
                end = likelihood(like, par)
                changed = L.copy()
                changed[0] = end[0]
                states = []
                logs = [algo.stable(p, w, L) for algo in (e, h)]
                for route, (a, first), key in zip(PAIRS, inputs, keys, strict=True):
                    d, u = route
                    direct, ref = reference(parts, w, L, route)
                    proof_end = proof(parts, end, u)
                    post = norm(w * proof_end)
                    assert not prev.contradict(key, proof(parts, L, u), w)
                    check = norm(norm(w * first) * (proof_end / first))
                    lh = logs[int(d == "h")][0]
                    logz = logs[int(u == "h")][1]
                    v = read(parts, w, changed, route, False)[0]
                    err = max(
                        err,
                        abs(a - direct).max(),
                        abs(a[0] - v[0]).max(),
                        abs(a - lh).max(),
                        abs(np.log(first) - logz).max(),
                        abs(np.log(ref) - logz).max(),
                        abs(post - check).max(),
                    )
                    states.append(
                        prev.next_odds(
                            prev.encode(w), (proof_end, pi, 0.2, key, "memory")
                        )
                    )
                for i, j in [(0, 1), (2, 3)]:
                    assert np.array_equal(act[i], act[j]) and np.array_equal(
                        ans[i], ans[j]
                    )
                for i, j in [(0, 2), (1, 3)]:
                    assert keys[i] == keys[j] and np.array_equal(states[i], states[j])
                ekey, hkey = keys[0], keys[1]
                tests = [
                    int(prev.contradict(ky, inputs[j][1], w))
                    for ky, j in ((ekey, 1), (hkey, 0))
                ]
                count += [
                    1,
                    int((act[0] != act[3]).sum()),
                    int((ans[0] != ans[3]).sum()),
                    int(ekey[0] != hkey[0]),
                    *tests,
                    int((abs(states[0] - states[1]) > 1.0e-10).any()),
                    int(prev.contradict(ekey, proof(parts, end, "e"), w)),
                    int(prev.contradict(hkey, proof(parts, end, "h"), w)),
                    int((rec.z == 0).sum()),
                ]
                w = prev.decode(states[3])
                ctx = commit(ctx, like, par["eps"], states[3])
        assert count[0] == 48 and err < 1e-10
        rows.append([count.tolist(), float(err)])
    assert len(rows) == 2
    return rows


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
