"""Hidden regimes with identical natural emissions and distinct transfer laws."""

import json

import numpy as np
import rtm_repair_memodaydory_mapleskyauk as t
from rtm_repair_memodaydory_mapleskyauk import a, b, m

SEEDS = range(164501001, 164501005)
MODELS = ((0.1, 0.0, 0.0), (1.0, 0.45, 9 / 11))
GRID = (0.0, 0.01, 0.05, 0.2, 0.5)
CLEAN = t.mode(MODELS, 2)


def ratio(response):
    return m.odds(response, g=0.45)


def bank(rates, grid=GRID):
    h = np.asarray(grid)[:, None]
    p = np.full((len(h), rates.shape[1]), 0.5)
    weights = np.ones_like(p)
    for r in rates:
        b = p * r
        z = 1 - p + b
        weights *= z
        p = h + (1 - 2 * h) * b / z
    return (p * weights).sum(0) / weights.sum(0)


def expand(rates, grid=GRID):
    out = den = 0.0
    for h in grid:
        left = right = 0.5
        for r in rates:
            left, right = (1 - h) * left + h * r * right, h * left + (1 - h) * r * right
        out += right
        den += left + right
    return out / den


def history(rng, n, k, L=16):
    return t.history(rng, n, m.H[k], MODELS, L, k == 7)


def controls(r, k):
    known = m.filter_state(r, m.H[k])
    return {
        "last": m.filter_state(r[-1:], 0.0),
        "four": m.filter_state(r[-4:], 0.0),
        "eight": m.filter_state(r[-8:], 0.0),
        "fixed": m.filter_state(r, 0.0),
        "single": m.filter_state(r),
        "known": 1 - known if k == 7 else known,
    }


def evaluate(rng, n, model, tab, state, rates, err):
    x = t.episode(rng, n, len(tab), 0.5)
    x.observe()
    q = t.query(x, rng, state, 0.5, CLEAN)
    z = t.score(x, model, tab, q, 0.5, CLEAN, rates, state, False)
    z["error"] = max(z["error"], err)
    assert z["error"] < 2e-12
    return z


def trial(seed, k, model, tab, n=2048):
    rng = np.random.default_rng(seed)
    log, state = history(rng, n, k)
    r = ratio(log.ask(True))
    post = bank(r)
    ref = expand(r)
    z = evaluate(
        rng,
        n,
        model,
        tab,
        state,
        dict(memory=post, expanded=ref, **controls(r, k)),
        float(abs(post - ref).max()),
    )
    assert sum(z["scores"]["expanded"][1]) == sum(z["scores"]["expanded"][2]) == 0
    return z


def batch(seed):
    model = b.fit(seed)
    tab = t.tables(model, (8,))[8]
    return [0, [trial(seed + 100 * k, k, model, tab) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
