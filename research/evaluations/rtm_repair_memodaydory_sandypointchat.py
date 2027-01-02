"""Factor a one-session reversal separately from a lasting redraw."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_copperfirthswift as y
from rtm_repair_memodaydory_copperfirthswift import b, c, d, e, m, x

SEEDS = range(154001001, 154001005)
GRID = (0.0, 0.05, 0.1, 0.15, 0.25, 0.5)
CASES = ((0.125, 0.125), (0.0, 0.0), (0.25, 0.0), (0.0, 0.25), (0.25, 0.25), (0.5, 0.0))


class Choice(NamedTuple):
    eps: float
    hazard: float
    weight: np.ndarray


def scenario(seed, n, k):
    if k in (7, 8, 9):
        return y.scenario(seed, n, {7: 5, 8: 6, 9: 8}[k])[:2]
    rng = np.random.default_rng(seed)
    tags = rng.random((9, n)) < 0.5
    eps, h = CASES[k - 1]
    law = m.schedule(rng, n, 8)
    base = law[0].copy()
    kind = rng.random(n)
    for t in range(9):
        if t:
            base = np.where((rng.random(n) < h)[:, None], law[t], base)
        mode = (tags[t] & (kind >= 0.4)) ^ (rng.random(n) < eps)
        law[t] = np.where(
            (kind >= 0.8)[:, None], law[t], np.where(mode[:, None], base[:, ::-1], base)
        )
    return tags, (b.Tool(rng, (n, 2), b.Params(delta=rate), 6) for rate in law)


def factors(likes, tags, r, eps, h, dense=False):
    L = y.mix(likes, eps)
    mat = m.a.transition(r, h) if dense else None

    def advance(post):
        if dense:
            return post @ mat
        return (1 - h) * post + h * post.sum(1, keepdims=True) * r

    fixed = flipped = r
    for j, row in enumerate(L):
        fixed = advance(fixed * row)
        flipped = advance(flipped * x.exchange(row, tags[j]))
    return fixed, flipped, (likes @ r).prod(0)


def fit(seed, n=4096):
    p, coef, plan, R, _ = d.train(seed)
    tags, stream = scenario(seed + 30000, n, 1)
    _, idx = m.history(stream, plan)
    t = next(stream)
    _, last = c.execute(t, plan)
    assert t.calls == 6 * n
    L = m.likelihood(plan, [*idx, last])
    h, grid = m.estimate(R.ravel(), L)
    options = {}
    score = {}
    for i in GRID:
        for j in GRID:
            weight, obj = x.estimate(factors(L, tags, R.ravel(), i, j))
            options[i, j] = Choice(i, j, weight)
            score[i, j] = obj[-1]

    def best(eok, hok):
        allowed = [p for p in score if (eok or p[0] == 0) and (hok or p[1] == 0)]
        return options[max(allowed, key=score.get)]

    modes = {
        "memory": best(True, True),
        "temporary": best(True, False),
        "lasting": best(False, True),
        "neither": best(False, False),
    }
    return m.Model(p, coef, plan, R, h), modes, grid, list(score.values())


def read(L, tags, r, q, dense=False):
    parts = factors(L, tags, r, q.eps, q.hazard, dense)
    return y.read(parts, tags[-1], r, q.weight, q.eps)[:2]


def trial(seed, k, model, options, n=m.N):
    _, _, plan, R, h = model
    r = R.ravel()
    tags, stream = scenario(seed, n, k)
    buf, archive = m.history(stream, plan)
    L = m.likelihood(plan, archive)
    priors = m.priors(plan, archive, R, h)
    priors["renew"] = priors.pop("memory")
    del priors["fixed"]
    for key, choice in options.items():
        priors[key] = read(L, tags, r, choice)[0]
    q = options["memory"]
    priors["direct"], post = read(L, tags, r, q, True)
    np.testing.assert_allclose(priors["memory"], priors["direct"], rtol=0, atol=2e-12)
    t = next(stream)
    log, idx = c.execute(t, plan)
    assert t.calls == 6 * n
    sig = b.observe_target(t)
    v = e.moments(plan, idx)
    xyz = {key: m.normalize(v, a) for key, a in priors.items()}
    pred = {
        key: (m.direct_vote if key == "direct" else b.decode)(p, sig)
        for key, p in xyz.items()
    }
    pred.update(
        y.controls(
            t,
            y.Model(model, q.eps, q.weight, q.weight),
            tags,
            buf,
            log,
            sig,
            xyz["memory"],
        )
    )
    unasked = m.likelihood(plan, [c.address(y.u.unpack(row), True) for row in buf])
    rem = read(unasked, tags, r, q)[0]
    pred["ignored"] = b.decode(
        m.normalize(e.moments(plan, c.address(log, True)), rem), sig
    )
    return {"scores": m.scores(t, pred), "posterior": post.mean(0).tolist()}


def batch(s):
    model, options, grid, trace = fit(s)
    return {
        "parameters": model.params,
        "prior": model.prior.tolist(),
        "hazard": model.hazard,
        "grid": grid,
        "trace": trace,
        "choices": {
            k: [v.eps, v.hazard, v.weight.tolist()] for k, v in options.items()
        },
        "rows": [trial(s + j * 100, k, model, options) for j, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
