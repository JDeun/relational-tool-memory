"""Only past session evidence selects the next joint operator. All policies get the same log."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_dunewaxwing as a
from rtm_repair_memodaydory_dunewaxwing import ALPHA, b, c, e, u

d = u.d
SEEDS = range(152301001, 152301005)
GRID = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
N = 8192
CASES = tuple(range(1, 10))


class Model(NamedTuple):
    params: b.Params
    coef: object
    plan: object
    prior: np.ndarray
    hazard: float


def schedule(rng, n, case):
    if case not in CASES:
        raise ValueError(case)
    if case in (4, 8):
        laws = np.array(
            [[0.05, 0.05], [0.5, 0.5], [0.95, 0.95], [0.05, 0.95], [0.95, 0.05]]
        )
        ids = rng.choice(5, size=(9, n), p=(0.25, 0.25, 0.25, 0.125, 0.125))
        if case == 4:
            for i in range(1, 9):
                ids[i] = np.where(rng.random(n) < 0.15, ids[i], ids[i - 1])
        return laws[ids]
    if case <= 3:
        v = [(0.05, 0.85), (0.85, 0.05), (0.05, 0.05)][case - 1]
        return np.broadcast_to(v, (9, n, 2))
    left, right = (0.12, 0.8) if case == 9 else (0.05, 0.95)
    x = np.where((rng.random(n) < 0.5)[:, None], [left, right], [right, left])
    y = np.tile(x, (9, 1, 1))
    if case == 7:
        y[7] = 0.5
    else:
        y[{5: 5, 6: 8, 9: 6}[case] :] = x[:, ::-1]
    return y


def sessions(seed, n, case):
    rng = np.random.default_rng(seed)
    for delta in schedule(rng, n, case):
        p = b.Params(0.06, 0.82, delta, 0.18) if case == 9 else b.Params(delta=delta)
        yield b.Tool(rng, (n, 2), p, 6)


def history(stream, plan):
    records = []
    indices = []
    for _ in range(8):
        t = next(stream)
        log, idx = c.execute(t, plan)
        assert t.calls == 6 * len(idx)
        records.append(u.pack(log))
        indices.append(idx)
    return np.stack(records), np.stack(indices)


def likelihood(plan, indices):
    return np.stack([a.evidence(e.moments(plan, idx)) for idx in indices])


def estimate(r, likes):
    values = [float(a.forward(likes, r, h)[-1].sum()) for h in GRID]
    return GRID[int(np.argmax(values))], values


def fit(seed, adapter=True, n=4096):
    p, coef, plan, R, _ = d.train(seed, adapter)
    stream = sessions(seed + 30000, n, 4)
    buf, idx = history(stream, plan)
    t = next(stream)
    _, last = c.execute(t, plan)
    assert t.calls == 6 * n and buf.shape == (8, 6, n)
    likes = likelihood(plan, [*idx, last])
    h, score = estimate(R.reshape(-1), likes)
    return Model(p, coef, plan, R, h), score


def normalize(v, prior):
    # (X,Y) rule-pair weights may differ for every stream.
    x, y = v[:, 0], v[:, 1]
    w = prior.reshape(-1, 3, 3) / np.outer(ALPHA, ALPHA)

    def inner(l, r):
        return np.einsum("ni,nij,nj->n", l, w, r)

    q, f = x[:, :3], x[:, 3:]
    r, g = y[:, :3], y[:, 3:]
    t = inner(q, r)
    return inner(f, r) / t, inner(q, g) / t, inner(f, g) / t


def independent(plan, idx, R, h):
    prior = np.stack([R.sum(1), R.sum(0)])
    p = prior
    for k in idx:
        raw = p * e.moments(plan, k)[..., :3] / ALPHA
        p = (1 - h) * raw / raw.sum(-1, keepdims=True) + h * prior
    return p[:, 0, :, None] * p[:, 1, None, :]


def priors(plan, idx, R, h):
    r = R.ravel()
    l = likelihood(plan, idx)
    p = a.forward(l, r, h)[2]
    dense = a.forward(l, r, h, True)[2]
    np.testing.assert_allclose(p, dense, rtol=0, atol=2e-13)
    return {
        "memory": p,
        "direct": dense,
        "retain": a.forward(l, r, 0.0)[2],
        "forget": r,
        "fixed": d.OLD,
        "product": d.remove_link(R),
        "independent": independent(plan, idx, R, h),
    }


def direct_vote(xyz, sig):
    raw = b.observation_mass(xyz, sig)
    z = raw.argmax(-1)
    q = raw / raw.sum(-1, keepdims=True)
    return np.column_stack((z >= 2, z % 2 == 1)), np.column_stack(
        [q[:, 2:].sum(1), q[:, 1::2].sum(1)]
    )


def controls(pred, t, log, idx, buf, archive, model, xyz, sig):
    p, w, plan, R, h = model
    n = len(idx)
    full = np.full(n, (p.low + p.high) / 2)
    pred["removed"] = b.solo((full, full, full**2), sig)
    i, j, z = xyz
    s = p.low + p.high
    pred["invert"] = b.decode((s - i, s - j, s * s - s * (i + j) + z), sig)
    no = np.stack([c.address(u.unpack(q), True) for q in buf])
    prior = a.forward(likelihood(plan, no), R.ravel(), h)[2]
    pred["ignored"] = b.decode(
        normalize(e.moments(plan, c.address(log, True)), prior), sig
    )
    prob = b.residual(p, w, log, *t.read(6))
    pred["adapter"] = prob > 0.5, prob
    pred["marginal"] = b.decode(xyz, sig, True)
    np.testing.assert_array_equal(
        np.stack([c.address(u.unpack(q)) for q in buf]), archive
    )
    np.testing.assert_array_equal(c.address(u.unpack(u.pack(log))), idx)


def scores(t, pred):
    for i in (0, 1):
        np.testing.assert_allclose(
            pred["memory"][i], pred["direct"][i], rtol=0, atol=2e-13
        )
    truth = t.truth[6]
    good = pred["memory"][0] == truth
    groups = b.strata(t)
    return {k: b.compare(v, truth, good, groups) for k, v in pred.items()}


def trial(seed, case, model, n=N):
    _p, _w, plan, R, h = model
    stream = sessions(seed, n, case)
    buf, archive = history(stream, plan)
    prior = priors(plan, archive, R, h)
    t = next(stream)
    log, idx = c.execute(t, plan)
    assert t.calls == 6 * n
    v = e.moments(plan, idx)
    sig = b.observe_target(t)
    xyz = {k: normalize(v, weight) for k, weight in prior.items()}
    pred = {
        k: (direct_vote if k == "direct" else b.decode)(value, sig)
        for k, value in xyz.items()
    }
    controls(pred, t, log, idx, buf, archive, model, xyz["memory"], sig)
    return {"scores": scores(t, pred)}


def batch(seed, trial_fn=trial):
    model, grid = fit(seed)
    return {
        "parameters": model.params,
        "prior": model.prior.tolist(),
        "hazard": model.hazard,
        "grid": grid,
        "rows": [trial_fn(seed + j * 100, k, model) for j, k in enumerate(CASES)],
    }


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
