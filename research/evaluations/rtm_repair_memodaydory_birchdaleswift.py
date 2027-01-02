"""Feed the trust posterior back into the choice of live calendar probe."""

import json

import numpy as np
import rtm_repair_memodaydory_coralbeachtern as v
from rtm_repair_memodaydory_coralbeachtern import a, g, j, l, z

SEEDS = range(265101001, 265101013)


def choose(tabs, pool, p, wide):
    if wide:
        # Explicitly sum the two mode columns before taking a maximum over UTC pairs.
        by_mode = tabs[:, :, 0] @ pool[:4] * p[0] + tabs[:, :, 1] @ pool[4:] * p[1]
        values = by_mode.max(-1).sum(1)
    else:
        values = g.value(tabs, p, pool)
    return j.d.f.rank(values)


def live(seed, k, params, null, method):
    counts, prior = params
    wide = method == "direct"
    st = l.start(wide)
    log = np.zeros(len(prior))
    baseline = 0.0
    trust = 0.5
    signs = []
    trace = []
    notes = []
    for n, event in enumerate(v.release(seed, 4, k, null)):
        modes = st.reshape(len(prior), -1, 2).sum(1)
        trained = l.soft(prior + log) @ modes
        if wide:
            trust = v.confidence((st, log), prior, baseline)
        p = trust * trained + (1 - trust) * v.OFF
        target = {"direct": p, "memory": p, "trained": trained, "off": v.OFF}[method]
        menu = []

        def select(tabs, bits, pool, menu=menu, target=target, p=p, trained=trained):
            menu.append(tabs)
            idx = choose(tabs, pool, target, wide)
            if method == "memory":
                other = choose(tabs, pool, trained, False)
                absent = choose(tabs, pool, v.OFF, False)
                notes.append(
                    {"diff": int(idx != other), "different_off": int(idx != absent)}
                )
            return idx

        row = l.h.pull(z.law(counts[event[0].flag]), event, select)
        ev = menu[0][row[2], int(row[7][3])].sum(1)
        trace.append((row, ev))
        signs.append(row[6])
        st, mass = l.advance(st, ev, signs, wide)
        log += np.log(mass)
        baseline += np.log(v.OFF @ ev)
        trust = trust * (trained @ ev) / (p @ ev)
    records = v.pending(trace, prior)
    if method == "memory":
        for (_, _, diag), note in zip(records, notes, strict=True):
            diag.update(note)
        return records
    remap = {
        "direct": {"separate": "direct"},
        "trained": {"analytic": "trained", "cross": "memory", "plain": "now"},
        "off": {"blind": "now", "adaptive_off": "memory"},
    }[method]
    return [(row, {k: ids[r] for k, r in remap.items()}, {}) for row, ids, _ in records]


def prepare(seed, k, params, null):
    logs = [
        live(seed, k, params, null, m) for m in ("memory", "trained", "direct", "off")
    ]
    for (first, ids, _), (ref, other, _) in zip(logs[0], logs[2], strict=True):
        assert first[2] == ref[2] and np.array_equal(first[7], ref[7])
        assert ids["memory"] == other["separate"]
    assert not any(row[1].done for log in logs for row, _, _ in log)
    return logs


def trial(seed, k, params):
    groups = [prepare(seed, k, params, null) for null in (False, True)]
    arms = tuple(key for log in groups[0] for key in log[0][1])
    main, alt = [g.compare(group, arms, "analytic", seed, k) for group in groups]
    for rows in zip(*[log for group in groups for log in group], strict=True):
        assert all(row[0] == rows[0][0][0] for row, _, _ in rows)
        assert len({row[1].checked for row, _, _ in rows}) == 1
    main.update(null=alt)
    return main


def batch(seed):
    params = l.train(seed)
    return [trial(seed, k, params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
