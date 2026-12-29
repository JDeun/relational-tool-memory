"""Schedule repeat probes by the value of changing a downstream prediction."""

import json

import numpy as np
import rtm_repair_memodaydory_coralbrooklark as core
from rtm_repair_memodaydory_coralbrooklark import a, d, g, h

SEEDS = range(205501001, 205501005)


def policy(prior, rate, available, yes_u, no_u, margin, cost):
    c = (2 * rate - 1) / rate

    def immediate(p):
        u = yes_u * p + no_u * (1 - p)
        return np.maximum(0.0, u * (1.0 + margin) - 1.0)

    limit = np.zeros(len(prior), int)
    # A changed response identifies the copy channel. All other replies give a unique path.
    value = immediate(prior)
    best = value.copy()
    reach = np.ones(len(prior))
    score = np.zeros(len(prior))
    p = prior.copy()
    for depth in range(1, 9):
        changed = reach * p * c
        score += changed * immediate(1.0) - cost * reach
        reach -= changed
        p = core.update(p, rate)
        candidate = score + reach * immediate(p)
        better = (candidate > best + 1.0e-12) & (available >= depth)
        limit[better] = depth
        best[better] = candidate[better]
    return limit, best - value


def schedule(x, model, req, v, op, wt, table, cost):
    f, y = x.task.flag, x.task.ans
    post = core.posterior(model.rate, x.typ)

    def pred(p):
        return core.prob(f, y, model, p)

    tool = v._replace(u=np.ones_like(v.u))
    mass = a.c.mix(h.project(tool, op, table, True), wt)
    mass /= mass.sum(1, keepdims=True)
    ids = np.arange(len(f)), g.public(v)
    pub = mass[ids].copy()
    mass[ids] = 0.0
    margin = mass.max(1) - pub
    available = (x.typ.request == x.typ.response).sum(0) * req
    return policy(
        post,
        model.rate,
        available,
        pred(np.ones_like(post)),
        pred(np.zeros_like(post)),
        margin,
        cost,
    )


def sensor(x, model, req, v, op, wt, views):
    f, y = x.task.flag, x.task.ans
    limit, value = schedule(x, model, req, v, op, wt, views[0][0][2], 0.001)
    eligible = limit > 0
    _old, cur, first, changed, count = core.revisit(x, model, eligible, limit)

    def val(q):
        return core.prob(f, y, model, q)

    assert np.all(count <= limit)
    alt = {
        "unchecked": v.u,
        "once": val(first),
        "copied": val(np.ones_like(cur)),
        "separate": val(np.zeros_like(cur)),
    }
    report = [
        int(z.sum()) for z in (req, eligible, count > 0, count, changed, count > 1)
    ]
    report.extend(
        [
            int(limit.sum()),
            int(np.rint(value.sum() * 1.0e6)),
            int(((f == y) & (count > 0)).sum()),
        ]
    )
    return val(cur), alt, report


def trial(seed, k, trained, n=256):
    return core.study_one(seed, k, trained, n, experiment=sensor)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
