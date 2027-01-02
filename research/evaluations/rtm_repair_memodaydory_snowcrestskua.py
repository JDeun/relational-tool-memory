"""Restore each reader's original evidence scale without undoing the changed posterior."""

import json

import numpy as np
import rtm_repair_memodaydory_cobaltpondlark as r
from rtm_repair_memodaydory_starlingwoodlark import like

SEEDS = range(330301001, 330301009)


def rescale(state, obs, base):
    row, mask, pack = obs
    first = state.p * like(base[0], mask)[None]
    joint = state.p * like(row, mask)[None]
    old = first.sum()
    new = joint.sum()
    assert 0 < new <= old + 1e-12
    ev = row[3] * (old / new)
    edit = (*row[:3], ev, *row[4:])
    restored = state.p * like(edit, mask)[None]
    assert (
        abs(restored.sum() - old) < 1e-10
        and abs(restored / old - joint / new).max() < 1e-10
    )
    return (edit, mask, (ev, *pack[1:])), float(new / old)


def factor(ar, p, models, base, seq, audit):
    t = audit["t"]
    states = r.readers(ar, p, models, False)
    info = []
    for j, e in enumerate(seq):
        obs = e[:3]
        for key, s in states.items():
            packet = obs
            if t == j:
                packet, fraction = rescale(s, obs, base[j])
                info.append(fraction)
            pred = s.see(*packet)
            if j == t and key == "memory":
                audit["restored_gain"] = float(s.gain)
                assert (
                    abs(
                        s.belief
                        - np.r_[np.asarray(audit["post"])[:3], sum(audit["post"][3:])]
                    ).max()
                    < 1e-10
                )
            if j < t or t < 0:
                assert np.array_equal(e[3][key], pred)
            if key == "adjust":
                assert abs(e[3][key] - pred).max() < 1e-10 or (t >= 0 and j > t)
            e[3]["scale_" + key] = pred
    audit["fraction"] = info


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    select=r.choose,
    allow=r.surprise,
    **kw,
):
    pattern, ar, logs, p, baseline, checks, details = r.observations(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    seq, trace, audit = r.cross(p, ar, models, baseline, checks, details)
    factor(ar, p, models, baseline, seq, audit)
    revised = r.restoration(ar, flips, coef, models, seq)
    err = r.duplicate(p, ar, seq, models, r.PATHS, r.r.forward)
    routes = {k: (0, k) for k in seq[0][3]}
    assert next(iter(routes)) == "memory" and all(set(e[3]) == set(routes) for e in seq)
    out, rows = r.score([(logs, seq)], routes)
    t = audit["t"]
    when = max(0, t)
    out["at"] = r.q.a.summary([rows[when]], tuple(routes))
    out["after"] = r.q.a.summary(rows[when:], tuple(routes))
    out["later"] = r.q.a.summary(rows[when + 1 :], tuple(routes)) if when < 19 else None
    out.update(
        error=err,
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=r.classify(flips),
        revised=revised,
        audit=audit,
    )
    out["causes"] = {
        key: r.evaluate([z[1] for z in data[1]][1:], pattern[4:23])
        for key, data in trace.items()
    }
    out["_pending"] = r.pending(p, ar, seq)
    return out


def study(seeds):
    return r.model.study(
        seeds,
        train=r.r.train,
        run=run,
        paths_fn=lambda: r.PATHS,
        cls=r.r.State,
        execute=r.r.forward,
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
