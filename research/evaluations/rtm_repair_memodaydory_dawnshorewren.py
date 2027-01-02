"""Allocate explicit prior mass to an unchanged relation over the entire history."""

import json

import numpy as np
import rtm_repair_memodaydory_redhillpipit as joint
from rtm_repair_memodaydory_redhillpipit import (
    KINDS,
    a,
    b,
    factor,
    g,
    gate,
    h,
    m,
    marginal,
    pick,
    prepare,
    rank,
    release,
    transact,
    votes,
)

SEEDS = range(268901001, 268901013)


def origin(start):
    z = np.flatnonzero(start.reshape(10, -1).sum(1))
    assert len(z) == 1
    return int(z[0])


def hazard(n):
    return 1 / (47 - n) if 1 <= n <= 23 else 0.0


def update(state, ev, signs, coef, base, method):
    rate = hazard(len(signs))
    if method == "direct":
        mass = state * ev[:, None, None, None, None, None, :]
        post = mass / mass.sum()
        x, y = gate(state, post, ev, coef)
        pg = post.reshape(10, -1).sum(1)
        raw = np.stack(
            [
                np.zeros_like(q)
                if p == 0
                else p * b.advance(q, obs, signs, change=(x, y))
                for p, q, obs in zip(pg, state, ev, strict=True)
            ]
        )
        matrix = np.eye(10)
        matrix[base] = rate / 9
        matrix[base, base] = 1 - rate
        nxt = (matrix.T @ raw.reshape(10, -1)).reshape(state.shape)
    elif method == "diffuse":
        return joint.update(state, ev, signs, coef)
    else:
        raw = joint.update(state, ev, signs, coef, "fixed")
        if method == "fixed":
            return raw
        nxt = raw + rate * raw[base] / 9
        nxt[base] = (1 - rate) * raw[base]
        if method == "product":
            nxt = nxt.reshape(10, -1).sum(1)[
                :, None, None, None, None, None, None
            ] * nxt.sum(0)
    assert abs(nxt.sum() - 1) < 1e-11
    return nxt


def periods(seed, k, logs, report):
    # Reuse completed ratings only after all policies have finished.
    turn = int(a.stream(seed, 96, k).integers(6, 13))
    rows = []
    for frames in zip(*logs, strict=True):
        hits, choice, answers, stats = {}, {}, {}, {}
        for row, ids, info in frames:
            assert row[1].done
            for key, idx in ids.items():
                choice[key] = row[2]
                answers[key] = row[4][idx]
                hits[key] = tuple(
                    u == v for u, v in zip(answers[key], row[1].checked, strict=True)
                )
            stats.update(info)
        rows.append((hits, choice, answers, stats))
    arms = tuple(report["scores"])
    assert g.r.a.summary(rows, arms)["scores"] == report["scores"]
    report.update(
        pre=g.r.a.summary(rows[:turn], arms), post=g.r.a.summary(rows[turn:], arms)
    )


def replay(trace, start, coef, broken):
    state = start
    signs = []
    outputs = []
    for n, (row, tabs) in enumerate(trace):
        signs.append(row[6] ^ int(broken and n in (3, 9, 15)))
        idx = pick(votes(tabs, row[5], marginal(state)), row[2], row[7][1])
        state = update(state, row[3], signs, coef, origin(start), "memory")
        outputs.append((state, idx))
    return outputs


def live(events, params, method):
    laws, start, coef = params
    state = start
    signs = []
    records = []
    trace = []
    after = []
    for n, event in enumerate(events):
        gm = marginal(state)
        row, tabs, table = transact(event, laws, gm, method == "direct")
        i, y = row[2], row[7][1]
        idx = pick(table, i, y)
        stats = {}
        if method == "memory":
            q = factor(gm)

            def read(prob, tabs=tabs, row=row, i=i, y=y):
                return pick(votes(tabs, row[5], prob), i, y)

            late = votes(tabs, row[5], q)
            ids = {
                "memory": idx,
                "late": pick(late, i, y),
                "opposite": read(gm[:, ::-1]),
                "off": read(np.outer(gm.sum(1), m.OFF)),
            }
            stats = {
                "initial": round(1e9 * gm[origin(start)].sum()),
                "swap": int(rank(late.max(2).sum(1)) != i),
                "depend": round(1e9 * abs(gm - q).sum() / 2),
                "revision": int(n in (6, 12, 18)),
            }
            trace.append((row, tabs))
        else:
            ids = {method: idx}
        signs.append(row[6])
        state = update(state, row[3], signs, coef, origin(start), method)
        after.append(state)
        records.append((row, ids, stats))
    if method == "memory":
        bad = replay(trace, start, coef, True)
        for flag in (False, True, False):
            for n, (st, idx) in enumerate(replay(trace, start, coef, flag)):
                ref, answer = bad[n] if flag else (after[n], records[n][1]["memory"])
                assert ref.tobytes() == st.tobytes() and idx == answer
        for (_, ids, d), (_, alt) in zip(records, bad, strict=True):
            d["restored"] = int(d["revision"] and ids["memory"] != alt)
    return records, after


def trial(seed, k, params, kind, rewire):
    args = prepare(params, k % 2)
    logs = []
    held = None
    for method in ("memory", "direct", "product", "fixed", "diffuse"):
        trace, states = live(release(seed, 4, k, kind, rewire), args, method)
        if method == "memory":
            held = states
        if method == "direct":
            for (r, v, stats), (s, w, _), p, q in zip(
                logs[0], trace, held, states, strict=True
            ):
                assert r[2] == s[2] and r[7] == s[7] and v["memory"] == w["direct"]
                tv = abs(p - q).sum() / 2
                assert tv < 1e-11
                stats["tv"] = round(tv * 1e15)
        logs.append(trace)
    report = m.score(seed, k, logs)
    report["rewired"] = rewire
    periods(seed, k, logs, report)
    return report


def batch(seed, kind, rewire):
    params = h.fit(seed)
    return [trial(seed, k, params, kind, rewire) for k in range(8)]


def study(seeds):
    kinds = [KINDS[i % 3] for i in range(len(seeds))]
    return {
        "version": a.version(),
        "kinds": kinds,
        "batches": [batch(seed, kinds[i], i % 6 >= 3) for i, seed in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
