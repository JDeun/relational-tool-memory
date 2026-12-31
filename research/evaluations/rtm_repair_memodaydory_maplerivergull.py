"""Certify agreement before reading the complete conditional network."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_autumncreekjay as b
from rtm_repair_memodaydory_autumncreekjay import d, f, rank
from rtm_repair_memodaydory_orchidvaleauk import a, e, j, u

SEEDS = range(272501001, 272501009)


def grouped(cells):
    links = u.LINK[:, cells[u.LEFT], cells[u.RIGHT]].astype(np.int64)
    # The first three edges compare the other cells with cell zero.
    codes = links[:, :3] @ np.array([1, 2, 4])
    assert set(codes.tolist()) == set(range(7))
    return (2 * codes[:, None] + np.arange(2)).ravel()


def build(weights):
    cells = np.arange(4)
    groups = grouped(cells)
    cache = np.empty((16, 14, 4))
    for i, values in enumerate(product((-1, 1), (-1, 1), (-1, 1), (0, 1))):
        obs = np.array((1.0, *values))
        p = e.components((obs, cells, None), weights[0], True)
        cache[i, groups] = p
        assert np.allclose(cache[i, groups], p, rtol=0, atol=1e-13)
    cache.flags.writeable = False
    return cache


def index(obs):
    return int(np.dot(obs[1:4] > 0, [8, 4, 2]) + obs[4])


def short(post, known, h, w, cache):
    obs, cells, mapping = known
    mass = np.bincount(grouped(cells), weights=post.ravel(), minlength=14)
    n = int((mass > 0).sum())
    order = np.argsort(-mass, kind="stable")[:n]
    line = cache[index(obs)]
    total = np.zeros(4)
    best = int(np.argsort(mapping)[rank(h)])
    remaining = float(mass.sum())
    for count, k in enumerate(order, 1):
        total += mass[k] * line[k]
        remaining -= mass[k]
        if (
            count < n
            and total[best] - max(total[i] for i in range(4) if i != best)
            > remaining + 1e-9
        ):
            return h, (count, n, 1)
    assert abs(total.sum() - 1) < 1e-10
    alt = total[np.argsort(mapping)]
    raw = np.array(
        [
            1.0,
            0.5 * abs(post - j.factor(post)).sum(),
            1 - post.sum(1).max(),
            post.sum(0).min(),
            obs[4],
            (1 + obs[1]) / 2,
        ]
    )
    return b.route(raw / raw.sum(), alt, h, w), (n, n, 0)


def read(post, payload, model):
    _, info, known = payload
    fit, cache = model
    target = post.ravel() @ info[2]
    decision, _ = short(post, known, target, fit[0][0][0], cache)
    full = b.predict(post, info, fit)
    assert np.max(abs(decision - full["memory"])) < 1e-11
    return {"memory": decision, "direct": full["direct"]}


def trial(seed, k, kind, interrupt, params, weights, model):
    laws, start, coef = j.prepare(params, k % 2)
    state = other = start
    fit, cache = model
    trace, ref, records, signs, counts = [], [], [], [], []
    for event in d.release(seed, k, kind, interrupt):
        gm = j.marginal(state)
        row, tabs, q = j.transact(event, laws, gm, False)
        i, y = row[2], row[7][1]
        known = u.visible(row, event[1], event[4])
        post = e.posterior(gm, row[3])
        h = q[i, y, :4] / q[i, y].sum()
        decision, cost = short(post, known, h, fit[0][0][0], cache)
        counts.append(cost)
        # The following full paths are validation only.
        info = d.inputs(row, tabs, known, weights)
        preds = b.predict(post, info, fit)
        preds["uncut"] = preds["memory"]
        for name in ("uncut", "direct"):
            assert (
                rank(decision) == rank(preds[name])
                and np.max(abs(decision - preds[name])) < 1e-11
            )
        preds["memory"] = decision
        assert np.max(abs(h - preds["analytic"])) < 1e-11
        alt = j.votes(tabs, row[5], j.marginal(other), True)
        assert i == rank(alt.max(2).sum(1)) and np.max(abs(q - alt)) < 1e-11
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        other = j.update(other, row[3], signs, coef, "direct")
        assert abs(state - other).sum() < 2e-11
        records.append((row, preds))
        ref.append((state, decision))
        trace.append(((info[0], info, known), row[6]))
    bad = d.replay(trace, start, coef, model, read, True)
    restored = None
    for flag in (False, True, False):
        check = d.replay(trace, start, coef, model, read, flag)
        if not flag:
            snapshot = [p.tobytes() for _, p in check]
            assert restored is None or snapshot == restored
            restored = snapshot
        for (s, p), (st, pt) in zip(check, bad if flag else ref, strict=True):
            assert (
                s.tobytes() == st.tobytes()
                and np.max(abs(p - pt)) < 1e-11
                and rank(p) == rank(pt)
            )
    summary = u.score(seed, k, kind, records, bad)
    summary["interrupt"] = interrupt
    summary["damaged_answers"] = sum(
        rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)
    )
    summary["reads"] = np.sum(counts, 0).tolist()
    return summary


def batch(seed, idx, weights, model):
    params = j.h.fit(seed)
    return [
        trial(
            seed, k, u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, params, weights, model
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    fit = b.train(d.calibrate(seeds[0] + 40000, weights))
    cache = build(weights)
    reports = [batch(s, i, weights, (fit, cache)) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [cache.nbytes, *[v[1] for v in fit[0]]],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
