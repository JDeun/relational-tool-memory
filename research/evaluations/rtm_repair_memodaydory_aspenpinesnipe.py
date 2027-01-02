"""Keep evidence of a switch but hide which replacement relation best explains it."""

import json

import numpy as np
from rtm_repair_memodaydory_dawnshorewren import origin, periods, replay, update
from rtm_repair_memodaydory_redhillpipit import (
    KINDS,
    a,
    factor,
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

SEEDS = range(269101001, 269101007)


def project(gm, base, n, method):
    if method == "uniform":
        out = gm.copy()
        use = np.arange(10) != base
        out[use] = gm[use].mean(0)
        return out
    if method == "schedule":
        weights = np.full(10, n / (46 * 9))
        weights[base] = 1 - n / 46
        return np.outer(weights, gm.sum(0))
    return gm


def live(events, params, method):
    laws, start, coef = params
    state = start
    signs = []
    records = []
    trace = []
    after = []
    for n, event in enumerate(events):
        gm = project(marginal(state), origin(start), n, method)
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
            ids.update(
                {
                    arm + "_reader": read(project(gm, origin(start), n, arm))
                    for arm in ("uniform", "schedule")
                }
            )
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
        state = update(
            state,
            row[3],
            signs,
            coef,
            origin(start),
            method if method not in ("schedule", "uniform") else "memory",
        )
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
    for method in (
        "memory",
        "direct",
        "product",
        "fixed",
        "diffuse",
        "uniform",
        "schedule",
    ):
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
