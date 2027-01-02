"""A context bit can index a relation, be irrelevant, or describe a fresh device."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_riverbaythrush as m
from rtm_repair_memodaydory_riverbaythrush import ALPHA, b, c, d, e, u

SEEDS = range(152701001, 152701005)
PERM = np.arange(9).reshape(3, 3).T.ravel()


class Model(NamedTuple):
    base: m.Model
    weight: np.ndarray


def exchange(r, mode):
    return np.where(mode[:, None], r[:, PERM], r)


def scenario(seed, n, k):
    rng = np.random.default_rng(seed)
    tags = rng.random((9, n)) < 0.5
    if k in (4, 8):
        laws = m.schedule(rng, n, 8)
        if k == 4:
            value = rng.random(n)
            swap = (value >= 0.4) & (value < 0.8)
            init = laws[0].copy()
            for j in range(9):
                row = np.where((swap & tags[j])[:, None], init[:, ::-1], init)
                laws[j] = np.where((value >= 0.8)[:, None], laws[j], row)
    else:
        x, y = {1: (0.05, 0.85), 2: (0.05, 0.85), 3: (0.05, 0.05), 9: (0.12, 0.80)}.get(
            k, (0.05, 0.95)
        )
        init = np.where((rng.random(n) < 0.5)[:, None], [x, y], [y, x])
        follow = tags.copy() if k in (1, 5, 7, 9) else np.zeros_like(tags)
        if k in (5, 6):
            follow[-1] ^= True
        laws = np.where(follow[:, :, None], init[:, ::-1], init)
        if k == 7:
            laws[-2] = 0.5

    def stream():
        for delta in laws:
            p = b.Params(0.06, 0.82, delta, 0.18) if k == 9 else b.Params(delta=delta)
            yield b.Tool(rng, (n, 2), p, 6)

    return tags, stream()


def factors(likes, tags, r):
    keep = likes.prod(0) * r
    flip = np.where(tags[: len(likes), :, None], likes[:, :, PERM], likes).prod(0) * r
    fresh = (likes @ r).prod(0)
    return keep, flip, fresh


def estimate(inputs):
    constant, flip, other = inputs
    L = np.column_stack((constant.sum(1), flip.sum(1), other))
    weight = np.full(3, 1 / 3)
    steps = []
    for j in range(33):
        prob = L @ weight
        steps.append(float(np.log(prob).sum() + np.log(weight).sum()))
        if j < 32:
            z = 1 + weight * ((1 / prob) @ L)
            weight = z / z.sum()
    assert min(np.diff(steps)) >= -1.0e-8
    return weight, steps


def fit(seed, adapter=True, n=4096):
    p, coef, plan, R, _ = d.train(seed, adapter)
    tags, stream = scenario(seed + 30000, n, 4)
    _, idx = m.history(stream, plan)
    t = next(stream)
    _, current = c.execute(t, plan)
    assert t.calls == 6 * n
    L = m.likelihood(plan, [*idx, current])
    h, grid = m.estimate(R.ravel(), L)
    weight, trace = estimate(factors(L, tags, R.ravel()))
    return Model(m.Model(p, coef, plan, R, h), weight), grid, trace


def read(states, tag, r, weight):
    fixed, flipped, fresh = states
    flipped = exchange(flipped, tag)
    w = np.column_stack((fixed.sum(1), flipped.sum(1), fresh)) * weight
    w /= w.sum(1, keepdims=True)
    fixed = fixed / fixed.sum(1, keepdims=True)
    flipped = flipped / flipped.sum(1, keepdims=True)
    return (
        w[:, 0, None] * fixed + w[:, 1, None] * flipped + w[:, 2, None] * r,
        w,
        fixed,
        flipped,
    )


def recurrent(likes, tags, r, weight):
    # 19 masses instead of multiplying three complete likelihoods.
    n = likes.shape[1]
    x = np.broadcast_to(np.r_[r * weight[0], r * weight[1], weight[2]], (n, 19)).copy()
    for j, row in enumerate(likes):
        x[:, :9] *= row
        x[:, 9:18] *= exchange(row, tags[j])
        x[:, 18] *= row @ r
        x /= x.sum(1, keepdims=True)
    return x[:, :9] + exchange(x[:, 9:18], tags[-1]) + x[:, 18, None] * r, x


def coords(v, w):
    x, y = v[:, 0], v[:, 1]

    def cross(l, r):
        return np.einsum("ni,nij,nj->n", l, w, r)

    l, f = x[:, :3], x[:, 3:]
    r, g = y[:, :3], y[:, 3:]
    return cross(l, r), cross(f, r), cross(l, g), cross(f, g)


def select(end, prior, coin, literal=False):
    w = prior.reshape(-1, 3, 3) / np.outer(ALPHA, ALPHA)
    both, no, yes = end
    mass = coords(both, w)[0]
    z = []
    for j in (0, 1):
        score = np.zeros(len(coin))
        for reply in (no, yes):
            values = both.copy()
            values[:, j] = reply[:, j]
            score += b.utility(coords(values, w), literal)
        z.append(score / mass)
    return b.choose(np.stack(z, 1), coin)


def actions(t, plan, idx, model, priors):
    obs = c.symbol(*t.read(5))
    coin = t.coins[5][:, 0]
    end = b.ending(plan, idx, obs, model.base.params)
    best = select(end, priors["memory"], coin)
    raw = select(end, priors["direct"], coin, True)
    np.testing.assert_array_equal(best, raw)
    return {
        "memory": best,
        "variance": c.choose(plan.gain[-1], idx, obs, coin, "best"),
        "renew": select(end, priors["renew"], coin),
    }


def trial(seed, k, model, n=m.N):
    _p, _coef, plan, R, h = model.base
    r = R.ravel()
    tags, stream = scenario(seed, n, k)
    buf, archive = m.history(stream, plan)
    l = m.likelihood(plan, archive)
    priors = m.priors(plan, archive, R, h)
    priors["renew"] = priors.pop("memory")
    del priors["retain"]
    mem, state = recurrent(l, tags, r, model.weight)
    alt, w, fixed, flipped = read(factors(l, tags, r), tags[-1], r, model.weight)
    np.testing.assert_allclose(mem, alt, rtol=0, atol=2e-13)
    np.testing.assert_allclose(state[:, -1], w[:, 2], rtol=0, atol=2e-13)
    priors.update(memory=mem, direct=alt, always=flipped, never=fixed)
    t = next(stream)
    prefix, idx = b.prefix(t, plan)
    policy = actions(t, plan, idx, model, priors)
    rows = {key: c.step(t, 5, which) for key, which in policy.items()}
    assert t.calls == 8 * n
    sig = b.observe_target(t)
    pred = {}
    for key, row in rows.items():
        log = prefix + (row,)
        addr = idx * 7 + row.digit
        v = e.moments(plan, addr)
        if key == "variance":
            pred[key] = b.decode(m.normalize(v, mem), sig)
            pred["old_var"] = b.decode(m.normalize(v, priors["renew"]), sig)
        elif key == "renew":
            pred[key] = b.decode(m.normalize(v, priors[key]), sig)
            pred["new_read"] = b.decode(m.normalize(v, mem), sig)
        else:
            for name, weight in priors.items():
                z = m.normalize(v, weight)
                pred[name if name != "renew" else "new_request"] = (
                    m.direct_vote if name == "direct" else b.decode
                )(z, sig)
            m.controls(
                pred, t, log, addr, buf, archive, model.base, m.normalize(v, mem), sig
            )
            # Ignore all historical replies in both the context selector and the current decision.
            untested = np.stack([c.address(u.unpack(g), True) for g in buf])
            rem, _ = recurrent(m.likelihood(plan, untested), tags, r, model.weight)
            pred["ignored"] = b.decode(
                m.normalize(e.moments(plan, c.address(log, True)), rem), sig
            )
    return {
        "scores": m.scores(t, pred),
        "posterior": w.mean(0).tolist(),
        "requests": {
            key: int((v != policy["memory"]).sum()) for key, v in policy.items()
        },
    }


def batch(seed):
    model, grid, trace = fit(seed)
    x = model.base
    return {
        "parameters": x.params,
        "prior": x.prior.tolist(),
        "hazard": x.hazard,
        "grid": grid,
        "weight": model.weight.tolist(),
        "trace": trace,
        "rows": [trial(seed + j * 100, k, model) for j, k in enumerate(m.CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
