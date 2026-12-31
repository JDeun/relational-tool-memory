"""Cross the two readouts and priors on a fixed sequence of live confirmations."""

import json

import numpy as np
import rtm_repair_memodaydory_orchardbanksnipe as w
from rtm_repair_memodaydory_orchardbanksnipe import a, e, f, g, u

SEEDS = range(262101001, 262101005)
ARMS = (*e.h.BASE, "pooled", "full_exp", "selective")


def collision(pool):
    return (pool[:4].sum(0) > 0) & (pool[4:].sum(0) > 0)


def pooled(mat, pool, p):
    lo = mat[0] @ pool[:4]
    hi = mat[1] @ pool[4:]
    r = lo + hi
    s = np.divide(lo - hi, r, out=np.zeros_like(r), where=r > 0)
    score = r * (1 + (p[0] - p[1]) * s)
    raw = (mat * p[:, None]).ravel() @ pool
    assert np.max(abs(score - 2 * raw)) < 1e-12
    return f.rank(score / score.sum())


def annotate(log, trace, widths):
    state = u.start()
    signs = []
    for (row, ids, diag), approx in zip(log, e.d.c.route(trace, widths), strict=True):
        mat, pool = row[3], row[5]
        p = u.mode(state)
        q = np.array([1 - approx[4], approx[4]])
        overlap = collision(pool)
        mass = (mat.ravel() @ pool)[overlap].sum()
        ids.update(
            selective=ids["memory"],
            memory=ids["same"],
            direct=pooled(mat, pool, p),
            pooled=pooled(mat, pool, q),
            full_exp=e.d.b.late(mat, pool, p),
        )
        assert ids["pooled"] == ids["fast"] and ids["direct"] == ids["same"]
        diff = ids["same"] != ids["full_exp"]
        fast = ids["fast"] != ids["late"]
        assert overlap.any() or not (diff or fast)
        diag.update(
            collide=int(overlap.any()),
            shared=int(overlap.sum()),
            distinct=int(((pool.sum(0) > 0) & ~overlap).sum()),
            totalmass=round(1e9 * mass),
            expchange=int(diff),
            smallchange=int(fast),
            filterchange=int(ids["same"] != ids["fast"]),
            altchange=int(ids["full_exp"] != ids["late"]),
            bias=round(1e9 * abs(p[0] - q[0])),
        )
        signs.append(row[6])
        state = u.step(state, mat.sum(1), signs)


def compare(seed, k, counts, tables, widths):
    logs = [
        e.h.collect(seed, 4, k, counts, tables, lambda *args, t=t: w.choose(*args, t))
        for t in ("memory", "full")
    ]
    x, y = e.h.sessions(logs, widths, ())
    for (row, _, _), (other, _, _) in zip(x, y, strict=True):
        assert row[2] == other[2] and np.array_equal(row[7], other[7])
    annotate(x, logs[0][0], widths)
    return g.compare([x, y], ARMS, "analytic", seed, k)


def batch(seed):
    params = w.fit(seed)
    return [compare(seed, k, *params) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
