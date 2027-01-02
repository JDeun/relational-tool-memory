"""Test a fixed discovered local policy after delayed or structurally absent labels."""

import json

import numpy as np
import rtm_repair_memodaydory_rainfinch as r
import rtm_repair_memodaydory_riceowl as seq

w, d = r.w, r.d
SEEDS = range(69701001, 69701013)
LIMIT = 1024


def take(o, idx):
    return type(o)(*(x[idx] for x in o))


def decisions(m, system, o):
    p = r.priors(m, system, o)
    fallback = np.where((r.slot(o) == 0)[:, None], p["old"], p["cautious"])
    return r.plan(
        m,
        o,
        {
            "old": p["old"],
            "new": p["new"],
            "cautious": p["cautious"],
            "supported": fallback,
        },
    )


def observed(o, z, plans, l, name, coin, arrival, kind):
    a, j = plans["old"]
    b, k = plans[name]
    same = a == b
    choose = np.where(same, a, (coin < 0.5).astype(int))
    measure = w.probe(o, z, choose)
    q = np.where(choose == 0, 0.25, 1.0) if kind != "immediate" else np.ones(len(o.x))
    if kind == "absent":
        hidden = r.slot(o) == 0
        assert np.array_equal(a[hidden], b[hidden]) and np.array_equal(
            j[hidden], k[hidden]
        )
        q[hidden] = 0.0
    mask = arrival < q
    ix = np.flatnonzero(mask)
    y = w.fire(take(o, ix), take(z, ix)) @ r.KEY

    def hits(choice, p):
        win = np.zeros(len(o.x), int)
        t = choice[ix] == choose[ix]
        u = ix[t]
        if len(u):
            win[u] = d.predict(p[u], l[u], choice[u], measure[u])[0][:, 2] == y[t]
        return win

    old, alt = hits(a, j), hits(b, k)
    contrast = np.where(
        same, alt - old, np.where(b == choose, 2 * alt - 1, 1 - 2 * old)
    )
    raw = np.where(mask, contrast, 0)
    weighted = np.zeros(len(mask))
    weighted[ix] = raw[ix] / (4 * q[ix])
    assert abs(weighted).max() <= 1
    return raw, weighted, int(mask.sum())


def validate(rng, m, system, profile):
    v, z = r.sample(rng, profile, LIMIT)
    p, l = decisions(m, system, v)
    coin = rng.random(LIMIT)
    arrival = rng.random(LIMIT)
    x, _, _ = observed(v, z, p, l, "cautious", coin, arrival, "immediate")
    raw, adj, n = observed(v, z, p, l, "cautious", coin, arrival, "late")
    _, revert, t = observed(v, z, p, l, "supported", coin, arrival, "absent")
    return {
        key: seq.mixture(q)
        for key, q in {
            "full": x,
            "naive": raw,
            "adjusted": adj,
            "revert": revert,
        }.items()
    }, [n, t]


def group(rng, m, mode):
    profile = (mode, int(rng.integers(4)))
    system = r.discover(rng, m, profile)
    when, counts = validate(rng, m, system, profile)
    o, z = r.sample(rng, profile, 256)
    p, l = decisions(m, system, o)
    # Apply the frozen decision before the one test observation.
    for k, t in when.items():
        p[k] = p[("supported" if k == "revert" else "cautious") if t else "old"]
    out = r.execute(o, z, p, l)
    return {"when": when, "counts": counts, "scores": r.grade(o, z, out)}


def trial(seed):
    rng = np.random.default_rng(seed)
    m = r.train(rng)
    return [group(rng, m, i) for i in range(5)]


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
