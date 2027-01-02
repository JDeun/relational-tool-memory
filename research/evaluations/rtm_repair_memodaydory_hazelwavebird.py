"""Retain group weights and one transition distribution with an exact inactive marginal."""

import json

import numpy as np
import rtm_repair_memodaydory_spruceheathfinch as z
from rtm_repair_memodaydory_snowyplainthrush import a, b, c, d, e, f, h, j, rank, u, v

SEEDS = range(274901001, 274901009)


def pack(group, q):
    assert abs(q[1, ..., 0] - q[1, ..., 1]).max() < 1e-12
    return group, q[0].copy(), q[1].sum(-1)


def start(params, flag):
    counts, prior, weights = params
    laws, chosen = j.z.v.c.sharpen(counts[flag])
    return laws, pack(np.asarray(chosen[10:], float), j.b.start(prior)), weights[0]


def unpack(state):
    group, on, off = state
    return group, z.expand((on[None], off[None]))[0]


def marginal(state):
    group, on, off = state
    return np.outer(group, on.reshape(-1, 2).sum(0) + off.sum() * 0.5)


def advance(state, ev, signs, coef):
    group, q = unpack(state)
    avg = group @ ev
    gm = marginal(state)
    mass = gm * ev
    post = mass / mass.sum()
    after = q * avg / mass.sum()
    x = np.array(
        [
            1.0,
            2 * q[0].sum() - 1,
            2 * after[0].sum() - 1,
            abs(avg[0] - avg[1]) / avg.sum(),
        ]
    )
    change = 1 / (1 + np.exp(-coef @ x))
    new = j.b.advance(q, avg, signs, change=change)
    return pack(j.MOVE.T @ post.sum(1), new)


def replay(trace, state, coef, model, broken):
    logs, signs = [], []
    for n, (info, bit) in enumerate(trace):
        p = h.predict(e.posterior(marginal(state), info[0]), info, model)
        signs.append(bit ^ int(broken and n in (3, 9, 15)))
        state = advance(state, info[0], signs, coef)
        logs.append((state, p["memory"]))
    return logs


def live(seed, k, kind, interrupt, params, weights, model):
    laws, initial, coef = start(params, k % 2)
    state = initial
    full = j.prepare(params, k % 2)[1]
    logs, ref, signs, trace = [], [], [], []
    certified = 0
    for event in d.release(seed, k, kind, interrupt):
        gm = marginal(state)
        row, tabs, q = j.transact(event, laws, gm, False)
        i, y = row[2], row[7][1]
        known = u.visible(row, event[1], event[4])
        post = e.posterior(gm, row[3])
        table = q[i, y, :4] / q[i, y].sum()
        decision = z.certify(post, known[0], table, model[0])
        if decision is None:
            info = d.inputs(row, tabs, known, weights)
            p = h.predict(post, info, model)
            decision = rank(p["memory"])
        else:
            certified += 1
            # A separate complete prediction for scoring the probabilities.
            info = d.inputs(row, tabs, known, weights)
            p = h.predict(post, info, model)
        other = j.marginal(full)
        explicit = j.votes(tabs, row[5], other, True)
        assert i == rank(explicit.max(2).sum(1)) and np.max(abs(q - explicit)) < 1e-11
        direct = h.predict(e.posterior(other, row[3]), info, model)["direct"]
        assert abs(p["memory"] - direct).max() < 1e-11 and decision == rank(
            p["memory"]
        ) == rank(direct)
        preds = {
            "memory": p["memory"],
            "direct": direct,
            "table_here": p["analytic"],
            "neural": p["neural"],
            "erased": p["erased"],
            "opposite": p["opposite"],
            "local_residual": p["residual"],
        }
        signs.append(row[6])
        state = advance(state, row[3], signs, coef)
        full = j.update(full, row[3], signs, coef, "direct")
        group, qnext = unpack(state)
        pg = j.marginal(full).sum(1)
        pt = full.sum(0)
        assert abs(group - pg).sum() < 1e-10 and abs(qnext - pt).sum() < 1e-10
        full = pg[:, None, None, None, None, None, None] * pt
        logs.append((row, preds))
        trace.append((info, row[6]))
        ref.append((state, p["memory"]))
    bad = replay(trace, initial, coef, model, True)
    for flag in (False, True, False):
        check = replay(trace, initial, coef, model, flag)
        for (st, p), (prior, q) in zip(check, bad if flag else ref, strict=True):
            assert all(
                x.tobytes() == y.tobytes() for x, y in zip(st, prior, strict=True)
            )
            assert p.tobytes() == q.tobytes() and rank(p) == rank(q)
    return logs, bad, ref, certified


def trial(seed, k, kind, interrupt, params, weights, model):
    args = seed, k, kind, interrupt, params, weights, model
    active, bad, ref, count = live(*args)
    table, _, _ = v.live(*args, False)
    summary = c.score(seed, k, kind, [active, table], bad)
    summary["interrupt"] = interrupt
    summary["certified"] = count
    summary["damaged_answers"] = sum(
        rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)
    )
    summary["clock_diff"] = sum(
        row[7] != r[7] for (row, _), (r, _) in zip(active, table, strict=True)
    )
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
    model = b.reader(seeds[0] + 40000, weights)
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    q = j.b.start(np.zeros(16))
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [10 * q.size, 10 + q[0].size + q[1, ..., 0].size],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
