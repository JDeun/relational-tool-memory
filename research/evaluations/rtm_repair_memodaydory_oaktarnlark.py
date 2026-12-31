"""Distinguish a change in conditional memory from a correction to the final weights."""

import json

import numpy as np
import rtm_repair_memodaydory_pineislepipit as c
from rtm_repair_memodaydory_birchdaleswift import choose
from rtm_repair_memodaydory_pineislepipit import a, b, l, m

SEEDS = range(266701001, 266701005)
METHODS = (
    "memory",
    "output",
    "direct",
    "now",
    "trained",
    "half",
    "cumulative",
    "share",
)


def read(state, old, cum, share):
    w = state[0].sum()
    cur = b.mode(state)
    assert np.max(abs(cur - (state[0].reshape(-1, 2).sum(0) + (1 - w) * m.OFF))) < 1e-11
    return {
        "memory": cur,
        "direct": cur,
        "output": w * old + (1 - w) * m.OFF,
        "now": m.OFF,
        "trained": old,
        "half": (old + m.OFF) * 0.5,
        "cumulative": cum * old + (1 - cum) * m.OFF,
        "share": share * old + (1 - share) * m.OFF,
    }


def live(seed, k, counts, prior, rule, method, release=m.release):
    wide = method == "direct"
    state = b.start(prior, wide)
    st = l.start(wide)
    log = np.zeros(16)
    cum = share = 0.5
    signs = []
    rows = []
    info = []
    for event in release(seed, 4, k):
        old = l.soft(log + prior) @ st.reshape(16, -1, 2).sum(1)
        pred = read(state, old, cum, share)
        menu = []

        def select(tabs, bits, pool, pred=pred, menu=menu):
            i = choose(tabs, pool, pred[method], wide)
            menu.append(tabs)
            if method == "memory":
                alt = choose(tabs, pool, pred["output"], False)
                info.append(
                    {
                        "diff": int(i != alt),
                        "drift": round(
                            1e9 * abs(pred["memory"][0] - pred["output"][0])
                        ),
                    }
                )
            return i

        row = l.h.pull(l.z.law(counts[event[0].flag]), event, select)
        ev = menu[0][row[2], int(row[7][3])].sum(1)
        rows.append((row, ev, pred, state[0].sum()))
        signs.append(row[6])
        change = rule(state, ev, signs)
        state = b.advance(state, ev, signs, wide, change=change)
        st, prob = l.advance(st, ev, signs, wide)
        log += np.log(prob)
        ratio = (old @ ev) / (m.OFF @ ev)
        cum = m.update(cum, ratio)
        share = 0.1 + 0.8 * m.update(share, ratio)
    if method == "memory":
        trace = [(row, ev) for row, ev, _, _ in rows]
        clean, bad = b.replay(trace, prior, rule)
        ext = b.run(trace, prior, wide=True, rule=rule)

        def extra(n, pred, diag):
            assert np.max(abs(clean[n] - ext[n])) < 1e-11
            actual = rows[n][2]
            for key in ("half", "cumulative", "trained", "share", "now"):
                assert np.max(abs(pred[key] - actual[key])) < 1e-11
            assert np.max(abs(b.mode(clean[n]) - actual["memory"])) < 1e-11
            diag.update(valid=round(1e9 * rows[n][3]), **info[n])
            pred.update(memory=actual["memory"], output=actual["output"])
            return pred, diag, b.mode(ext[n]), b.mode(bad[n])

        return m.pending(trace, prior, extra)
    results = []
    for row, _, pred, _ in rows:

        def pick(key, row=row, pred=pred):
            if wide:
                return m.j.p.h.pooled(row[3], row[5], pred[key])
            return m.g.pick(row[3], pred[key], row[5])

        if wide:
            ids = {"separate": pick("memory")}
        elif method == "output":
            ids = {"analytic": pick("output"), "cross": pick("memory")}
        else:
            ids = {"policy_" + method: pick(method)}
        results.append((row, ids, {}))
    return results


def trial(seed, k, params, make_rule=c.policy, release=m.release):
    counts, prior, weights = params
    rule = make_rule(weights[0])
    logs = [live(seed, k, counts, prior, rule, t, release) for t in METHODS]
    for (row, ids, _), (other, ref, _) in zip(logs[0], logs[2], strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
        assert ids["memory"] == ref["separate"]
    return m.score(seed, k, logs)


def batch(seed):
    params = c.fit(seed)
    return [trial(seed, k, params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
