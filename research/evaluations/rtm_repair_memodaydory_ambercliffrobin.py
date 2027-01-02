"""Test whether a common directional preference survives hidden-state pooling."""

import json

import numpy as np
import rtm_repair_memodaydory_ridgeoakgull as d
from rtm_repair_memodaydory_ridgeoakgull import a, f, g, u, utility, z

SEEDS = range(258101001, 258101005)
BASE = d.ARMS[: d.ARMS.index("first")]
ARMS = (*BASE, "positive", "negative")


def summarize(w, y_given_h, p, curve):
    # axes: action, response, hypothesis. The current response law is action independent.
    mass = y_given_h * w
    pooled = (p * mass).sum(2) / mass.sum(1)
    val = np.interp(p, utility.GRID, curve)
    conditional = (val * y_given_h).sum(1)
    blind = conditional @ w
    joint = np.interp(pooled, utility.GRID, curve) @ mass.sum(1)
    informed = conditional.max(0) @ w
    assert np.all(blind >= joint - 2e-12) and informed >= blind.max() - 2e-12
    return conditional, blind, joint, informed


def scores(state, signs, curve, tabs, bits):
    assert bits[0] != bits[1] and np.array_equal(tabs[0], tabs[1])
    w, modes = u.types(state)
    likelihood = tabs[0].sum(2)
    channel = likelihood @ modes.T
    probs = np.zeros((2, 2, 2))
    for i in range(2):
        for y, ev in enumerate(likelihood):
            nxt = u.step(state, ev, [*signs, bits[i]])
            mass, cond = u.types(nxt)
            expected = w * channel[y]
            assert np.max(np.abs(mass - expected / expected.sum())) < 2e-12
            probs[i, y] = cond[:, 1]
    return w, probs, summarize(w, channel, probs, curve)


def decide(state, signs, curve, tabs, bits, mode):
    metrics = {
        "live": 0,
        "agree": 0,
        "conflict": 0,
        "ties": 0,
        "failure": 0,
        "reordered": 0,
        "strictflip": 0,
        "linear": 0,
        "rulegap": 0,
        "filtergap": 0,
        "policygap": 0,
    }
    if len(signs) == 23:
        return 0, metrics
    _, p, (cond, blind, joint, inf) = scores(state, signs, curve, tabs, bits)
    avg, act = f.rank(blind), f.rank(joint)
    diff = cond[0] - cond[1]
    strict = bool(np.min(np.abs(diff)) > f.EPS)
    agree = strict and diff[0] * diff[1] > 0
    # Both possible next probabilities fall in one grid interval for each reply.
    short = bool(np.all(np.ptp(np.floor(64 * p[avg]), axis=1) == 0))
    loss = joint.max() - joint[avg]
    if short:
        assert loss < 2e-12
    if agree:
        assert avg == int(diff[0] < 0)
    metrics.update(
        live=1,
        agree=int(agree),
        conflict=int(strict and not agree),
        ties=int(not strict),
        failure=int(agree and loss > f.EPS),
        reordered=int(avg != act),
        strictflip=int(loss > f.EPS),
        linear=int(short),
        rulegap=round(1e9 * (inf - blind.max())),
        filtergap=round(1e9 * (blind.max() - joint.max())),
        policygap=round(1e9 * loss),
    )
    return (avg if mode == "main" else act), metrics


def collect(seed, block, k, counts, curves, choose):
    state = u.start()
    signs = []
    rows = []
    notes = []
    for event in u.release(seed, block, k):
        board, _, _, _, mask = event
        curve = curves[board.flag, 1 - mask[2]]

        def select(tabs, bits, pool, st=state, cv=curve):
            i, note = choose(st, signs, cv, tabs, bits, pool)
            notes.append(note)
            return i

        row = g.pull(z.law(counts[board.flag]), event, select)
        signs.append(row[6])
        if len(signs) < 24:
            state = u.step(state, row[3].sum(1), signs)
        rows.append(row)
    assert len(rows) == len(notes) == 24
    return rows, notes


def sessions(traces, widths, others):
    logs = [
        d.crossed(traces[0][0], widths, True),
        d.crossed(traces[1][0], widths, False),
    ]
    for item, metrics in zip(logs[0], traces[0][1], strict=True):
        assert not item[2].keys() & metrics.keys()
        item[2].update(metrics)
    for trace, name in zip(traces[2:], others, strict=True):
        logs.append(d.restricted(trace[0], name))
    assert all(not row[1].done for log in logs for row, _, _ in log)
    return logs


def validate(seed, k, counts, curves, widths):
    traces = [
        collect(
            seed,
            4,
            k,
            counts,
            curves,
            lambda s, l, c, t, b, p, mode=mode: decide(s, l, c, t, b, mode),
        )
        for mode in ("main", "joint")
    ]
    traces.extend(
        collect(
            seed,
            4,
            k,
            counts,
            curves,
            lambda s, l, c, t, b, p, bit=bit: (b[:2].index(bit), {}),
        )
        for bit in (0, 1)
    )
    return g.compare(
        sessions(traces, widths, ARMS[len(BASE) :]), ARMS, "analytic", seed, k
    )


def batch(seed):
    params = d.fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
