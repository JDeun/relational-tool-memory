"""Separate the effect of the active probe policy from answer calibration."""

import json

import numpy as np
import rtm_repair_memodaydory_hollybrookchat as c
import rtm_repair_memodaydory_tundrabeachtern as h
from rtm_repair_memodaydory_orchidvaleauk import a, e, j, rank, u
from rtm_repair_memodaydory_tundrabeachtern import d, f

SEEDS = range(272901001, 272901009)


def pull(event, laws, gm, weights, model):
    board, scout, service, bits, mask = event
    old = c.l.h.m.recover(board.history)
    x = c.l.h.m.decode(scout, service.first("same", True)) ^ int(old[scout.cell])
    tabs = j.menu(laws, board, scout, x, mask)
    out, pool = c.l.h.output_map(board)
    q = j.votes(tabs, pool, gm)
    assert np.allclose(q.sum((1, 2)), 1)
    values = np.zeros((2, 3))
    pending = {}
    for i in range(3):
        for y in range(2):
            ev = tabs[:, i, y].sum(2)
            row = board, None, i, ev, out, pool, bits[i], (x, y)
            known = u.visible(row, scout, mask)
            info = d.inputs(row, tabs, known, weights)
            post = e.posterior(gm, ev)
            preds = h.predict(post, info, model)
            py = q[i, y].sum()
            assert abs(py - (gm * ev).sum()) < 1e-11
            assert np.max(abs(preds["analytic"] * py - q[i, y, :4])) < 1e-11
            assert np.max(abs(preds["memory"] - preds["direct"])) < 1e-11
            values[:, i] += py * np.array(
                [preds["memory"].max(), preds["direct"].max()]
            )
            pending[i, y] = (ev, info, preds)
    i = rank(values[0])
    assert i == rank(values[1])
    req = board.options[i]
    y = c.l.h.m.decode(req, service.second("same", i)) ^ int(old[req.cell])
    ev, info, preds = pending[i, y]
    row = board, service, i, ev, out, pool, bits[i], (x, y)
    return row, info, preds


def live(seed, k, kind, interrupt, params, weights, model, active):
    laws, start, coef = j.prepare(params, k % 2)
    state = other = start
    trace, ref, records, signs = [], [], [], []
    for event in d.release(seed, k, kind, interrupt):
        gm = j.marginal(state)
        if active:
            row, info, p = pull(event, laws, gm, weights, model)
            assert rank(p["memory"]) == rank(p["direct"])
            preds = {
                "memory": p["memory"],
                "direct": p["direct"],
                "table_here": p["analytic"],
                "neural": p["neural"],
                "erased": p["erased"],
                "opposite": p["opposite"],
            }
        else:
            row, tabs, q = j.transact(event, laws, gm, False)
            i, y = row[2], row[7][1]
            info = d.inputs(row, tabs, u.visible(row, event[1], event[4]), weights)
            p = h.predict(e.posterior(gm, row[3]), info, model)
            assert rank(p["analytic"]) == j.pick(q, i, y)
            preds = {
                "analytic": p["analytic"],
                "fixed_reader": p["memory"],
                "output_fixed": p["residual"],
                "table_product": p["table_product"],
                "table_fit": p["table_fit"],
                "binary": p["binary"],
            }
        records.append((row, preds))
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        other = j.update(other, row[3], signs, coef, "direct")
        assert abs(state - other).sum() < 2e-11
        ref.append((state, p["memory"]))
        trace.append((info, row[6]))
    if not active:
        return records, None, 0
    bad = d.replay(trace, start, coef, model, h.predict, True)
    for flag in (False, True, False):
        check = d.replay(trace, start, coef, model, h.predict, flag)
        for (s, p), (st, pt) in zip(check, bad if flag else ref, strict=True):
            assert (
                s.tobytes() == st.tobytes()
                and p.tobytes() == pt.tobytes()
                and rank(p) == rank(pt)
            )
    return (
        records,
        bad,
        sum(rank(p) != rank(q) for (_, p), (_, q) in zip(ref, bad, strict=True)),
    )


def trial(seed, k, kind, interrupt, params, weights, model):
    active, bad, n = live(seed, k, kind, interrupt, params, weights, model, True)
    table, _, _ = live(seed, k, kind, interrupt, params, weights, model, False)
    summary = c.score(seed, k, kind, [active, table], bad)
    summary["interrupt"] = interrupt
    summary["damaged_answers"] = n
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
    model = h.train(d.calibrate(seeds[0] + 40000, weights))
    check = [v.tobytes() for v in model[:3]]
    reports = [batch(s, i, weights, model) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights) and check == [v.tobytes() for v in model[:3]]
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [v.tolist() for v in model[:2]],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
