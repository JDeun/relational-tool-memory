"""Session-level orientation noise in two shared-rule hypotheses."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_reedshoalrail as x
from rtm_repair_memodaydory_reedshoalrail import PERM, b, c, d, e, m, u

SEEDS = range(153601001, 153601005)
EPS = (0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


class Model(NamedTuple):
    base: m.Model
    eps: float
    weight: np.ndarray
    old: np.ndarray


def scenario(seed, n, k):
    rng = np.random.default_rng(seed)
    tags = rng.random((9, n)) < 0.5
    if k in (4, 8):
        laws = m.schedule(rng, n, 8)
        if k == 4:
            kind = rng.random(n)
            order = ((kind >= 0.4) & tags) ^ (rng.random((9, n)) < 0.125)
            init = laws[0].copy()
            paired = np.where(order[..., None], init[:, ::-1], init)
            laws = np.where((kind >= 0.8)[None, :, None], laws, paired)
    else:
        p, q = {1: (0.05, 0.85), 2: (0.05, 0.85), 3: (0.05, 0.05), 9: (0.12, 0.8)}.get(
            k, (0.05, 0.95)
        )
        init = np.where((rng.random(n) < 0.5)[:, None], [p, q], [q, p])
        switch = tags.copy() if k in (1, 5, 7, 9) else np.zeros_like(tags)
        if k in (5, 6):
            switch[-1] ^= True
        if k in (7, 9):
            switch ^= rng.random(tags.shape) < (0.25 if k == 7 else 0.15)
        laws = np.where(switch[..., None], init[:, ::-1], init)

    def stream():
        for delta in laws:
            spec = (
                b.Params(0.06, 0.82, delta, 0.18) if k == 9 else b.Params(delta=delta)
            )
            yield b.Tool(rng, (n, 2), spec, 6)

    # Evaluators may consult the true last law only after locking all decisions.
    return tags, stream(), laws[-1]


def mix(row, eps):
    return (1 - eps) * row + eps * row[..., PERM]


def factors(likes, tags, r, eps):
    v = mix(likes, eps)
    w = np.where(tags[: len(v), :, None], v[:, :, PERM], v)
    return v.prod(0) * r, w.prod(0) * r, (likes @ r).prod(0)


def read(parts, tag, r, weight, eps):
    raw = x.read(parts, tag, r, weight)
    # R is symmetric, including the independently redrawn component.
    return mix(raw[0], eps), raw[1], mix(raw[2], eps), mix(raw[3], eps)


def recurrent(likes, tags, r, weight, eps):
    state = np.broadcast_to(
        np.r_[weight[0] * r, weight[1] * r, weight[2]], (likes.shape[1], 19)
    ).copy()
    for t, row in enumerate(likes):
        obs = row + eps * (row[:, PERM] - row)
        state[:, :9] *= obs
        state[:, 9:18] *= x.exchange(obs, tags[t])
        state[:, 18] *= row @ r
        state /= state.sum(1, keepdims=True)
    z = state[:, :9] + x.exchange(state[:, 9:18], tags[-1])
    return z + eps * (z[:, PERM] - z) + state[:, 18, None] * r, state


def profile(likes, tags, r):
    weights = []
    obj = []
    for eps in EPS:
        w, trace = x.estimate(factors(likes, tags, r, eps))
        obj.append(trace[-1])
        weights.append(w)
    i = int(np.argmax(obj))
    return EPS[i], weights[i], weights[0], obj


def training(s, plan, n):
    tags, stream, _ = scenario(s + 30000, n, 4)
    _, idx = m.history(stream, plan)
    t = next(stream)
    _, cur = c.execute(t, plan)
    assert t.calls == 6 * n
    return m.likelihood(plan, [*idx, cur]), tags


def fit(seed, adapter=True, n=8192):
    p, coef, plan, R, _ = d.train(seed, adapter)
    likes, tags = training(seed, plan, n)
    h, grid = m.estimate(R.ravel(), likes)
    eps, w, old, obj = profile(likes, tags, R.ravel())
    return Model(m.Model(p, coef, plan, R, h), eps, w, old), grid, obj


def history(model, archive, tags):
    _, _, plan, R, h = model.base
    r = R.ravel()
    L = m.likelihood(plan, archive)
    parts = factors(L, tags, r, model.eps)
    mem, state = recurrent(L, tags, r, model.weight, model.eps)
    direct, w, never, always = read(parts, tags[-1], r, model.weight, model.eps)
    np.testing.assert_allclose(mem, direct, rtol=0, atol=2e-12)
    np.testing.assert_allclose(state[:, -1], w[:, 2], rtol=0, atol=2e-12)
    zero = x.factors(L, tags, r)
    priors = {
        "memory": mem,
        "direct": direct,
        "old": x.read(zero, tags[-1], r, model.old)[0],
        "past": x.read(parts, tags[-1], r, model.weight)[0],
        "current": read(zero, tags[-1], r, model.weight, model.eps)[0],
        "neither": x.read(zero, tags[-1], r, model.weight)[0],
        "renew": m.a.forward(L, r, h)[2],
        "independent": m.independent(plan, archive, R, h),
        "always": always,
        "never": never,
        "fresh": r,
        "product": d.remove_link(R),
    }
    return priors, w


def controls(t, model, tags, buf, log, sig, xyz):
    p, coef, plan, R, _h = model.base
    raw = np.stack([c.address(u.unpack(v), True) for v in buf])
    blank, _ = recurrent(
        m.likelihood(plan, raw), tags, R.ravel(), model.weight, model.eps
    )
    cur = e.moments(plan, c.address(log, True))
    i, j, z = xyz
    s = p.low + p.high
    mean = np.full(len(i), s / 2)
    prob = b.residual(p, coef, log, *t.read(6))
    return {
        "invert": b.decode((s - i, s - j, s * s - s * (i + j) + z), sig),
        "ignored": b.decode(m.normalize(cur, blank), sig),
        "removed": b.solo((mean, mean, mean**2), sig),
        "adapter": (prob > 0.5, prob),
        "marginal": b.decode(xyz, sig, True),
    }


def trial(seed, k, model, n=m.N):
    plan = model.base.plan
    tags, stream, _ = scenario(seed, n, k)
    buf, archive = m.history(stream, plan)
    priors, w = history(model, archive, tags)
    t = next(stream)
    log, idx = c.execute(t, plan)
    assert t.calls == 6 * n
    sig = b.observe_target(t)
    v = e.moments(plan, idx)
    xyz = {key: m.normalize(v, value) for key, value in priors.items()}
    pred = {
        key: (m.direct_vote if key == "direct" else b.decode)(z, sig)
        for key, z in xyz.items()
    }
    pred.update(controls(t, model, tags, buf, log, sig, xyz["memory"]))
    return {"scores": m.scores(t, pred), "posterior": w.mean(0).tolist()}


def batch(s, fn=trial):
    model, grid, obj = fit(s)
    z = model.base
    return {
        "parameters": z.params,
        "prior": z.prior.tolist(),
        "hazard": z.hazard,
        "grid": grid,
        "epsilon": model.eps,
        "profile": obj,
        "weight": model.weight.tolist(),
        "old": model.old.tolist(),
        "rows": [fn(s + 100 * j, k, model) for j, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
