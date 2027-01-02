"""Use the best immediate cell throughout and vary the direction repeatedly."""

import json

import numpy as np
import rtm_repair_memodaydory_wheatfieldchat as h
from rtm_repair_memodaydory_wheatfieldchat import a, e, g, j, u

SEEDS = range(264501001, 264501005)
EXTRA = ("separate", "no_floor", "greedy")


def policy(method):
    def select(st, signs, cfg, tabs, bits, pool):
        immediate = g.value(tabs, u.mode(st), pool)
        assert abs(immediate[0] - immediate[1]) < 1e-12
        i = j.d.f.rank(immediate)
        active = i == 0 and len(signs) < 23
        switch = keep = 0
        gain = 0.0
        if active and method != "greedy":
            cut = j.c.product(st)
            j.c.check(st, cut, tabs, pool)
            x, y = [
                j.next_scores(s, signs, cfg, tabs, bits, method == "full", True)
                for s in (st, cut)
            ]
            left, right = j.d.f.rank(x), j.d.f.rank(y)
            gap = float(x[left] - x[right])
            switch = int(left != right)
            keep = int(switch and gap >= 0.005)
            i = (
                right
                if method == "analytic"
                else left
                if method == "no_floor" or keep
                else right
            )
            gain = gap * keep
        assert immediate[i] >= immediate.max() - 1e-12
        note = {
            "active": int(active),
            "disagree": switch,
            "kept": keep,
            "gain": round(1e9 * gain),
        }
        return i, note if method == "memory" else {}

    return select


def compare(seed, k, params, rule=policy, others=EXTRA):
    counts, tables, widths = params
    logs = [
        h.collect(seed, 4, k, counts, tables, rule(tag))
        for tag in ("memory", "analytic", "full", *others[1:])
    ]
    streams = e.h.sessions(logs, widths, others)
    x, _y, z = streams[:3]
    j.p.h.annotate(x, logs[0][0], widths)
    for (row, ids, _), (other, ref, _) in zip(x, z, strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
        assert ids["memory"] == ref["separate"]
    for trace, _ in logs[:2]:
        u.restore(trace)
    report = g.compare(streams, (*j.c.ARMS, *others[1:]), "analytic", seed, k)
    for frames in zip(*streams, strict=True):
        assert len({row[1].checked for row, _, _ in frames}) == 1
    return report


def batch(seed):
    params = h.fit(seed)
    return [compare(seed, k, params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
