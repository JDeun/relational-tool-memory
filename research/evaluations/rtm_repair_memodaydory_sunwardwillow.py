"""Estimate expected destination accuracy and audit public-answer mistakes after prediction."""

import functools
import json
import operator
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_sprucebayfinch as sparse
from rtm_repair_memodaydory_amberstreamfinch import agent, core, u
from rtm_repair_memodaydory_gladehillwren import gain
from rtm_repair_memodaydory_mistyplainlark import options, score, support

SEEDS = range(213301001, 213301005)
KEYS = ("active", "varfree", "localfree", "randomfree")
TRANSITIONS = (
    ("original", "frozen"),
    ("guardref", "protected"),
    ("original", "protected"),
    ("unchecked", "protected"),
)


def destination(tail, q, p, mass, gap, dist):
    order = np.sort(dist, axis=1)
    a = order[:, -1]
    b = order[:, -2]
    mean = 0.5 * (a + b)
    delta = 0.5 * (a - b)
    best = np.maximum(mean + delta * (tail @ p), mean - delta * (tail @ p))
    assert np.all(best >= order[:, -3] - 1.0e-12)
    val = -mass[:, None] * best
    for sign in (-1, 1):
        weight = (mass[:, None] + sign * gap[:, None] * q) * p / 2
        hi = weight @ (mean[:, None] + delta[:, None] * tail).T
        lo = weight @ (mean[:, None] - delta[:, None] * tail).T
        val += np.maximum(hi, lo)
    return val.mean(1)


def observe(state, s, R, F, M, ask, prior, key):
    held, X, r = options(s, R)
    y = np.empty(384, int)
    y[:288] = ask(X[:288], r[:288])
    gap = u.p.context(R)[1]
    dist = R.reshape(len(held), -1)
    mass = np.sort(dist, axis=1)[:, -2:].sum(1)
    assert not held[r].any()
    obs = X[:288], r[:288], y[:288]
    logits, predict, kept = support(R, M, obs, state["old"])
    tail = predict(F.reshape(-1, 6)[held], np.flatnonzero(held))
    signal = agent.transfer(R, F, M, obs, state["old"])[0]
    tail = 0.5 * (tail + signal[held, None])
    history = []
    for j in range(288, 384, 16):
        sl = slice(j, j + 16)
        rr = np.repeat(r[sl], 64)
        qs = predict(np.tile(core.GRID, (16, 1)), rr)
        p = core.normalize(logits)
        spread, local = score(tail, qs, p, mass[rr], gap[rr])
        val = gain(tail * gap[held, None], qs, p, mass[rr], gap[rr])
        if key == "active":
            ref = destination(tail, qs, p, mass[rr], gap[rr], dist[held])
            np.testing.assert_allclose(ref, val, atol=1.0e-12, rtol=0.0)
        val = val.reshape(16, 64)
        local = local.reshape(16, 64)
        spread = spread.reshape(16, 64)
        best = np.argmax(np.round(val, 13), axis=1)
        own = np.argmax(np.round(local, 13), axis=1)
        alt = np.argmax(np.round(spread, 13), axis=1)
        quiet = val.max(1) < 1.0e-12
        best[quiet] = X[sl][quiet].astype(int) @ (1 << np.arange(6))
        if key == "active":
            X[sl] = core.GRID[best]
        elif key == "varfree":
            X[sl] = core.GRID[alt]
        elif key == "localfree":
            X[sl] = core.GRID[own]
        else:
            assert key == "randomfree"
        y[sl] = ask(X[sl], r[sl])
        reply = predict(X[sl], r[sl])
        actual = X[sl].astype(int) @ (1 << np.arange(6))
        v = val[np.arange(16), actual]
        a = local[np.arange(16), actual]
        history.append(
            [
                np.count_nonzero(best != own),
                np.count_nonzero(v > 1.0e-12),
                v.sum(),
                a.sum(),
                val.mean(1).sum(),
                quiet.sum(),
                np.count_nonzero(best != alt),
                np.sum(np.ptp(val, axis=1) < 1.0e-12),
            ]
        )
        logits = core.update(logits, reply, mass[r[sl]], gap[r[sl]], y[sl])
    num, live, util, owncost, avg, quiet, diff, equal = np.sum(history, axis=0)
    state[key + "trace"] = [
        kept,
        int(num),
        int(live),
        int(np.rint(1e9 * util)),
        int(np.rint(1e9 * owncost)),
        int(np.rint(1e9 * avg)),
    ]
    state[key + "flat"] = [int(quiet), int(diff), int(equal)]
    return (
        (X, r, y),
        held,
        [
            int(held.sum()),
            len(held),
            len(np.unique(r)),
            len(np.unique(r[288:])),
            int(np.rint(1e6 * (util - avg))),
            int(np.rint(gap[r[288:]].sum() * 1.0e6)),
        ],
    )


def changes(target, groups, pred, pub):
    log = []
    for a, b in TRANSITIONS:
        pre, post = pred[a], pred[b]
        right, after = pre == target, post == target
        for k in (0, 1):
            mask = groups == k
            for event in (after & ~right, right & ~after):
                sub = mask & event
                log.extend(
                    [
                        int(sub.sum()),
                        int(np.sum(sub & (post == pub))),
                        int(np.sum(sub & (pre == pub))),
                    ]
                )
    return log


def trial(seed, k, trained, rate, par, n=256):
    tap = {}
    before = core.gate.observe

    def spy(x, kind, req, v, *args, **kwargs):
        tap["public"] = core.gate.g.public(v).copy()
        return before(x, kind, req, v, *args, **kwargs)

    def interpret(key, state, R, F, M, obs, dense=False):
        if key == "static":
            return agent.transfer(R, F, M, obs, state["old"], dense, stay=True)
        data = sparse.net.describe(R, F, M, obs, state, dense)
        if key == "active" and not dense:
            state["data"] = data
        return sparse.apply(par, data, "dense" if dense else "sparse"), *data[2:]

    def extend(state, alt, info):
        sparse.common(state, par, alt, info)

    def extra(target, groups, pred, kw, record, state):
        record["compare"].extend(sparse.COMMON)
        kw["info"]["planning"] = functools.reduce(
            operator.iadd, (state[key + "trace"] for key in KEYS), []
        )
        kw["info"]["flat"] = functools.reduce(
            operator.iadd, (state[key + "flat"] for key in KEYS), []
        )
        kw["info"]["transitions"] = changes(target, groups, pred, tap["public"])
        for key in KEYS[1:]:
            assert kw["info"]["vs" + key][1] == 384

    with patch.object(core.gate, "observe", spy):
        return agent.compare(
            seed,
            k,
            trained,
            rate,
            n,
            controls=KEYS[1:],
            observe=observe,
            interpret=interpret,
            extend=extend,
            after=extra,
        )


def study(seeds):
    return [sparse.net.batch(s, trial, sparse.train) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
