"""Align the fitted value function with the permitted confirmation set."""

import json

import numpy as np
import rtm_repair_memodaydory_pinecliffgull as prev
from rtm_repair_memodaydory_ambercliffrobin import d, utility, z
from rtm_repair_memodaydory_pinecliffgull import a, b, e, f, g, h, u

SEEDS = range(260101001, 260101005)
ARMS = (*h.BASE, "full", "lag", "short")
GRID = utility.GRID


def schedule(samples, counts):
    curves = np.zeros((2, 2, 2, 65))
    bank = {(i, j): [] for i in range(2) for j in range(2)}
    for idx, trace in enumerate(samples):
        clean = (idx // 2) % 2
        for board, service, _, _, _, pool, _, x in trace:
            flag = board.flag
            tabs = g.menu(
                z.law(counts[flag]),
                board,
                service.scout.cell,
                int(x[2]),
                (1, 1, 1 - clean),
            )
            m = tabs.transpose(2, 0, 1, 3)
            lo = m[0] @ pool[:4]
            hi = m[1] @ pool[4:]
            by_response = lo + GRID[:, None, None, None] * (hi - lo)
            scores = by_response.max(-1).sum(-1)
            assert np.array_equal(scores[:, 0], scores[:, 1])
            curves[flag, clean, 0] += scores[:, 0]
            curves[flag, clean, 1] += scores.max(-1)
            bank[flag, clean].append(tabs[0].sum(2))
    assert all(len(x) == 192 for x in bank.values())
    curves /= 192
    assert np.diff(curves, n=2, axis=-1).min() >= -1e-12
    assert (curves[:, :, 1] >= curves[:, :, 0] - 1e-12).all()
    return {k: (*curves[k], np.array(v)) for k, v in bank.items()}


def fit(seed):
    counts = u.m.train(seed, z.Clock)
    train = d.b.training(seed, counts)
    return counts, schedule(train, counts), d.c.calibrate(train)


def choose(st, signs, pack, tabs, bits, pool, method):
    curve, three, _ = pack
    if method == "short":
        return b.myopic(st, signs, curve, tabs, bits, pool)
    if method != "memory":
        return prev.choose(
            st,
            signs,
            three if method == "analytic" else curve,
            tabs,
            bits,
            pool,
            method,
        )
    note = {
        "live": 0,
        "switched": 0,
        "loss": 0,
        "excess": 0,
        "points": 0,
        "optimistic": 0,
    }
    if len(signs) == 0:
        diff = three - curve
        note.update(
            points=65,
            excess=round(1e9 * diff.sum()),
            optimistic=int((diff > 1e-12).sum()),
        )
    limit = min(3, 23 - len(signs))
    if not limit:
        return 0, note
    channel = tabs[0].sum(2)
    mass = channel @ u.mode(st)
    p = e.reduce(st, signs, channel, limit)
    scores = e.value(p, mass, curve)[list(bits[:2])]
    choice = f.rank(scores)
    alt = f.rank(e.value(p, mass, three)[list(bits[:2])])
    note.update(
        live=1,
        switched=int(choice != alt),
        loss=round(1e9 * (scores.max() - scores[alt])),
    )
    return choice, note


def compare(seed, k, counts, tables, widths, arms, policy, exact=None):
    methods = ("memory", "analytic", *arms[len(h.BASE) :])
    logs = [
        h.collect(seed, 4, k, counts, tables, lambda *args, tag=tag: policy(*args, tag))
        for tag in methods
    ]
    sessions = h.sessions(logs, widths, arms[len(h.BASE) :])
    for frames in zip(*sessions, strict=True):
        first = frames[0][0]
        assert all(frame[0][2] in (0, 1) for frame in frames)
        if exact is not None:
            row, ids, _ = frames[methods.index(exact)]
            assert row[2] == first[2] and np.array_equal(row[7], first[7])
            assert frames[0][1]["same"] == ids[exact]
    return g.compare(sessions, arms, "analytic", seed, k)


def batch(seed):
    params = fit(seed)
    return [compare(seed, k, *params, ARMS, choose, "full") for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
