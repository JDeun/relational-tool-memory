"""Cross two trained gates on each real history and certify stable decisions."""

import json
from functools import partial

import numpy as np
import rtm_repair_memodaydory_aspenglenrail as h
from rtm_repair_memodaydory_aspenglenrail import a, b, c, d, g, l, m, z
from rtm_repair_memodaydory_birchdaleswift import choose

SEEDS = range(268101001, 268101007)
EPS = 1e-12
KINDS = ("steady", "return", "absent")


def certificate(values, base, widths, winner):
    # Duplicate functions share an exact first-index tie. Other ties remain open.
    dup = (base == base[winner]).reshape(len(values), -1).all(1)
    return bool(
        not dup[:winner].any()
        and np.all((values[winner] - values > widths + 2 * EPS) | dup)
    )


def decision(tabs, pool, p, q):
    x = tabs[:, :, 0] @ pool[:4]
    y = tabs[:, :, 1] @ pool[4:]
    w = np.stack([x, y], axis=-1)
    values = (x * p[0] + y * p[1]).max(-1).sum(1)
    bound = np.abs(x - y).max(-1).sum(1) * abs(q[1] - p[1])
    i = choose(tabs, pool, p, False)
    same = certificate(values, w, bound + bound[i], i)
    j = choose(tabs, pool, q, False)
    assert not same or i == j
    return i, same, int(i != j)


def answer(mat, pool, p, q):
    x = mat[0] @ pool[:4]
    y = mat[1] @ pool[4:]
    w = np.column_stack([x, y])
    value = w @ p
    i = g.pick(mat, p, pool)
    slope = y - x
    # Raw mass <= 1, so 2*EPS also covers the normalized rank tolerance.
    assert 0 < value.sum() <= 1 + 1e-12 and 0 < (w @ q).sum() <= 1 + 1e-12
    same = certificate(value, w, abs(slope - slope[i]) * abs(q[1] - p[1]), i)
    j = g.pick(mat, q, pool)
    assert not same or i == j
    return i, j, same


def scenario(seed, k, kind):
    if kind == "return":
        return h.release
    if kind == "steady":
        return h.normal
    assert kind == "absent"
    left, _ = m.window(seed, 4, k)
    return partial(h.release, span=(left, 25))


def paired(seed, k, params, release, reverse=False):
    counts, prior, weights = params
    rules = [c.policy(w) for w in weights]
    if reverse:
        rules.reverse()
    states = [b.start(prior), b.start(prior)]
    signs = []
    trace = []
    records = []
    raw = []
    for event in release(seed, 4, k):
        p, q = map(b.mode, states)
        info = []

        def select(tabs, bits, pool, p=p, q=q, info=info):
            i, cert, diff = decision(tabs, pool, p, q)
            info.append((tabs, cert, diff))
            return i

        row = l.h.pull(z.law(counts[event[0].flag]), event, select)
        tabs, cert, diff = info[0]
        ev = tabs[row[2], int(row[7][3])].sum(1)
        assert np.max(abs(ev / ev.sum() - row[3].sum(1))) < 1e-12
        first, other, fixed = answer(row[3], row[5], p, q)
        moved = abs(p[1] - q[1]) > EPS
        prefix = "other_" if reverse else ""
        stats = {
            prefix + key: int(val)
            for key, val in {
                "moved": moved,
                "stable_action": cert,
                "stable_answer": fixed,
                "active_action": cert and moved,
                "active_answer": fixed and moved,
                "swap": diff,
                "read_change": first != other,
                "drift": round(1e9 * abs(p[1] - q[1])),
            }.items()
        }
        if reverse:
            ids = {"constant": first, "context_reader": other}
        else:
            ids = {
                "memory": first,
                "fixed_reader": other,
                "opposite": g.pick(row[3], p[::-1], row[5]),
                "off": g.pick(row[3], m.OFF, row[5]),
            }
        trace.append((row, ev))
        raw.append(states[0])
        records.append((row, ids, stats))
        signs.append(row[6])
        states = [
            b.advance(st, ev, signs, change=rule(st, ev, signs))
            for st, rule in zip(states, rules, strict=True)
        ]
    if not reverse:
        clean, bad = b.replay(trace, prior, rules[0])
        direct = b.run(trace, prior, wide=True, rule=rules[0])
        for n, (row, ids, stats) in enumerate(records):
            assert (
                np.array_equal(clean[n], raw[n])
                and np.max(abs(direct[n] - raw[n])) < 1e-11
            )
            ids["direct"] = m.j.p.h.pooled(row[3], row[5], b.mode(direct[n]))
            assert ids["memory"] == ids["direct"]
            stats["revision"] = int(n in (6, 12, 18))
            stats["restored"] = stats["revision"] * int(
                g.pick(row[3], b.mode(bad[n]), row[5]) != ids["memory"]
            )
    return records


def trial(seed, k, params, kind):
    counts, prior, weights = params
    release = scenario(seed, k, kind)
    logs = [paired(seed, k, params, release, rev) for rev in (False, True)]
    logs.extend(
        d.live(seed, k, counts, prior, c.policy(weights[0]), name, release)
        for name in ("direct", "output", "now")
    )
    intact = True
    for (r, i, stats), (s, j, _), (t, w, _) in zip(*logs[:3], strict=True):
        assert (
            r[2] == t[2] and np.array_equal(r[7], t[7]) and i["memory"] == w["separate"]
        )
        intact = bool(intact and r[2] == s[2])
        stats["prefix"] = int(intact)
        if intact:
            assert (
                np.array_equal(r[7], s[7])
                and i["memory"] == j["context_reader"]
                and i["fixed_reader"] == j["constant"]
            )
    return m.score(seed, k, logs)


def batch(seed, kind, fit=h.fit):
    params = fit(seed)
    return [trial(seed, k, params, kind) for k in range(8)]


def study(seeds, fit=h.fit):
    kinds = [KINDS[i % 3] for i in range(len(seeds))]
    return {
        "version": a.version(),
        "kinds": kinds,
        "batches": [
            batch(seed, kind, fit) for seed, kind in zip(seeds, kinds, strict=True)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
