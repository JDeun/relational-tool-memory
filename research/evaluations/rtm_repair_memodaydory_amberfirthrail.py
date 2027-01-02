"""Optimize the next confirmation across both cells before seeing its response."""

import json

import numpy as np
from rtm_repair_memodaydory_aspencragtern import d, g, z
from rtm_repair_memodaydory_birchlakegull import GRID, a, f, h, u

SEEDS = range(260901001, 260901005)
ARMS = (*h.BASE, "full", "lag", "short", "nowonly")


def prepare(samples, counts):
    bank = {(i, j): [] for i in (0, 1) for j in (0, 1)}
    curves = d.utility.table(samples, counts)
    for i, trace in enumerate(samples):
        clean = (i // 2) % 2
        for board, s, _, _, _, pool, _, feat in trace:
            key = board.flag, clean
            tabs = g.menu(
                z.law(counts[board.flag]),
                board,
                s.scout.cell,
                int(feat[2]),
                (1, 1, 1 - clean),
            )[[0, 2]]
            bank[key].append(
                (tabs.sum(-1), tabs[:, :, 0] @ pool[:4], tabs[:, :, 1] @ pool[4:])
            )
    return {
        key: (curves[key], *[np.stack(xs, axis=1) for xs in zip(*v, strict=True)])
        for key, v in bank.items()
    }


def fit(seed):
    counts = u.m.train(seed, z.Clock)
    train = d.b.training(seed, counts)
    return counts, prepare(train, counts), d.c.calibrate(train)


def immediate(r, pack):
    _, _, lo, hi = pack
    p = r[:, 1, None, None, None, None]
    return (lo + p * (hi - lo)).max(-1).sum(-1)


def step1(st, signs, tabs, bits, lag=False):
    raw = np.stack(
        [
            u.step(st, ev, [*signs, i])
            for i, tab in zip(bits, tabs, strict=True)
            for ev in tab.sum(2)
        ]
    )
    if lag:
        local = raw.sum((1, 3), keepdims=True)
        raw = raw.sum(-1, keepdims=True) * local / local.sum(-1, keepdims=True)
    return raw


def joint(states, signs, bits, explicit):
    r = states.sum((1, 2, 3))
    if explicit:
        return np.array(
            [
                [
                    [
                        r[i, m]
                        * u.mode(u.step(s, np.eye(2)[m], [*signs, bits[i // 2], t]))[1]
                        for m in (0, 1)
                    ]
                    for t in (0, 1)
                ]
                for i, s in enumerate(states)
            ]
        )
    early, once, repeat = states.transpose(1, 0, 2, 3, 4)
    move = early * u.hazard(len(signs) + 2)
    marginal = (
        early - move + move[:, :, ::-1] + once + 0.6 * repeat + 0.4 * repeat[:, :, ::-1]
    )
    rate = np.array(
        [[u.rates([*signs, bit, t])[:, :, 0] for t in (0, 1)] for bit in bits]
    )
    q = np.einsum("sylom,stlo->sytm", marginal.reshape(3, 2, 3, 2, 2), rate).reshape(
        6, 2, 2
    )
    q[:, :, 1] = r[:, None, 1] - q[:, :, 1]
    return q


def action_values(r, q, pack):
    curve, channels, _, _ = pack
    ch = channels.reshape(-1, 2)
    mass = (r @ ch.T)[:, None, :]
    numer = q @ ch.T
    tail = (
        (mass * np.interp(numer / mass, GRID, curve))
        .reshape(len(r), 2, 2, -1, 2)
        .sum(-1)
    )
    right = immediate(r, pack)
    first = right[:, 0] + tail[:, :, 0].max(1)
    other = right[:, 1, None] + tail[:, :, 1]
    unrestricted = np.maximum(first[:, None], other)
    prefer = right[:, 0] - right[:, 1]
    limited = np.where(
        prefer[:, None] > f.EPS,
        first[:, None],
        np.where(prefer[:, None] < -f.EPS, other, unrestricted),
    )
    return unrestricted.mean((1, 2)), limited.mean((1, 2))


def objective(st, signs, pack, tabs, bits, pool, lag=False, explicit=False):
    p = u.mode(st)
    base = g.value(tabs, p, pool)
    if len(signs) == 23:
        return base, base
    states = step1(st, signs, tabs, bits, lag)
    r = states.sum((1, 2, 3))
    mass = tabs.sum(-1) @ p
    if len(signs) == 22:
        v = immediate(r, pack).max(1).mean(-1)
        score = base + (v.reshape(3, 2) * mass).sum(1)
        return score, score
    q = joint(states, signs, bits, explicit)
    full, limited = action_values(r, q, pack)
    return tuple(base + (v.reshape(3, 2) * mass).sum(1) for v in (full, limited))


def choose(st, signs, pack, tabs, bits, pool, method):
    if method == "nowonly":
        return f.rank(g.value(tabs, u.mode(st), pool)), {}
    if method == "short":
        return f.rank(d.expected(st, False, signs, pack[0], tabs, bits, pool)), {}
    score, restricted = objective(
        st, signs, pack, tabs, bits, pool, method == "lag", method == "full"
    )
    i, j = f.rank(score), f.rank(restricted)
    if method != "memory":
        return (j if method == "analytic" else i), {}
    assert np.min(score - restricted) > -1e-12
    now = g.value(tabs, u.mode(st), pool)
    return i, {
        "live": int(len(signs) < 22),
        "switched": int(i != j),
        "change_cell": int((i == 2) != (j == 2)),
        "third": int(i == 2),
        "sacrifice": int(now[i] < now.max() - f.EPS),
        "gain": round(1e9 * (score.max() - restricted.max())),
        "penalty": round(1e9 * (score.max() - score[j])),
    }


def compare(seed, k, counts, tables, widths, arms, policy):
    methods = ("memory", "analytic", *arms[len(h.BASE) :])
    logs = [
        h.collect(seed, 4, k, counts, tables, lambda *args, tag=tag: policy(*args, tag))
        for tag in methods
    ]
    sessions = h.sessions(logs, widths, arms[len(h.BASE) :])
    for frames in zip(*sessions, strict=True):
        first = frames[0][0]
        row, ids, _ = frames[methods.index("full")]
        assert row[2] == first[2] and np.array_equal(row[7], first[7])
        assert frames[0][1]["same"] == ids["full"]
    return g.compare(sessions, arms, "analytic", seed, k)


def batch(seed):
    params = fit(seed)
    return [compare(seed, k, *params, ARMS, choose) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
