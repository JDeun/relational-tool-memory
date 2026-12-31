"""Pair randomized and table-selected calibration on identical exogenous streams."""

import json

import numpy as np
import rtm_repair_memodaydory_brightlakechat as v
from rtm_repair_memodaydory_brightlakechat import a, c, d, e, f, h, j, rank, u

SEEDS = range(274101001, 274101009)


def prepare(event, laws, gm):
    board, scout, service, bits, mask = event
    old = c.l.h.m.recover(board.history)
    x = c.l.h.m.decode(scout, service.first("same", True)) ^ int(old[scout.cell])
    tabs = j.menu(laws, board, scout, x, mask)
    out, pool = c.l.h.output_map(board)
    q = j.votes(tabs, pool, gm)
    assert np.allclose(q.sum((1, 2)), 1) and not q[..., 4:].any()
    assert np.array_equal(q[0], q[1]) and bits[0] != bits[1]
    return old, x, tabs, out, pool, q


def observe(event, prepared, i):
    board, scout, service, bits, mask = event
    old, x, tabs, out, pool, _q = prepared
    req = board.options[i]
    y = c.l.h.m.decode(req, service.second("same", i)) ^ int(old[req.cell])
    ev = tabs[:, i, y].sum(2)
    row = board, service, i, ev, out, pool, bits[i], (x, y)
    return row, u.visible(row, scout, mask)


def history(seed, k, kind, interrupt, params, weights, randomize):
    laws, state, coef = j.prepare(params, k % 2)
    rng = a.stream(seed, 100, k) if randomize else None
    logs, samples, signs = [], [], []
    for event in d.release(seed, k, kind, interrupt):
        gm = j.marginal(state)
        pre = prepare(event, laws, gm)
        proposed = rank(pre[-1].max(2).sum(1))
        i = int(rng.integers(3)) if randomize else proposed
        row, known = observe(event, pre, i)
        info = d.inputs(row, pre[2], known, weights)
        post = e.posterior(gm, row[3])
        sample, _ = d.views(post, info)
        assert rank(sample[4]) == j.pick(pre[-1], i, row[7][1])
        samples.append(sample)
        if randomize:
            pred = {"memory": sample[2], "direct": sample[2], "random_table": sample[4]}
        else:
            pred = {"table_train": sample[4], "other_train": sample[2]}
        logs.append((row, pred))
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
    return logs, samples


def calibration(first, weights, n=8):
    groups = [[], []]
    counts = np.zeros((2, 3), int)
    for idx, seed in enumerate(range(first, first + n)):
        params = j.h.fit(seed)
        for k in range(8):
            kind = u.KINDS[(idx + k) % 4]
            interrupt = (idx + k) % 8 >= 4
            pair = [
                history(seed, k, kind, interrupt, params, weights, flag)
                for flag in (True, False)
            ]
            logs = [p[0] for p in pair]
            dummy = [(None, p["memory"]) for _, p in logs[0]]
            c.score(seed, k, kind, logs, dummy)
            for arm, (batch, features) in enumerate(pair):
                for (row, _), sample in zip(batch, features, strict=True):
                    counts[arm, row[2]] += 1
                    groups[arm].append(
                        (*sample, np.eye(4)[row[4].index(row[1].checked)])
                    )
    assert np.all(counts.sum(1) == n * 192)
    assert counts[1, 1] == 0 and np.all(counts[0] > 0)
    return [h.train(samples) for samples in groups], counts


def trial(seed, k, kind, interrupt, params, weights, models):
    args = seed, k, kind, interrupt, params, weights
    active, bad, n = v.live(*args, models[0], True)
    table, _, _ = v.live(*args, models[0], False)
    old, _, _ = v.live(*args, models[1], True)
    old_table, _, _ = v.live(*args, models[1], False)
    for (row, p), (other, q) in zip(old_table, table, strict=True):
        assert row[2] == other[2] and row[7] == other[7] and not row[1].done
        assert np.array_equal(p["analytic"], q["analytic"])
    prev = [(row, {"old": p["memory"], "old_here": p["table_here"]}) for row, p in old]
    fixed = [(row, {"old_fixed": p["fixed_reader"]}) for row, p in old_table]
    report = c.score(seed, k, kind, [active, table, prev, fixed], bad)
    report.update(
        interrupt=interrupt,
        damaged_answers=n,
        old_changes=sum(
            int(r[2] != s[2]) for (r, _), (s, _) in zip(old, table, strict=True)
        ),
    )
    return report


def batch(seed, idx, weights, models):
    params = j.h.fit(seed)
    return [
        trial(
            seed, k, u.KINDS[(idx + k) % 4], (idx + k) % 8 >= 4, params, weights, models
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    models, counts = calibration(seeds[0] + 40000, weights)
    check = [v[0].tobytes() for v in models]
    reports = [batch(s, i, weights, models) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights) and check == [v[0].tobytes() for v in models]
    return {"version": a.version(), "batches": reports, "fit": counts.tolist()}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
