"""Train a joint relation and intervention filter on the evidence alone."""

import json

import numpy as np
import rtm_repair_memodaydory_meadowprion as m

c = m.c
SEEDS = range(73501001, 73501007)
BITS = np.arange(16)[:, None] >> np.arange(4) & 1
SIGN = 1.0 - 2 * BITS
COUNT = BITS.sum(1)
SIZE = np.bincount(COUNT)
DIST = COUNT[np.arange(16)[:, None] ^ np.arange(16)]
MECH = np.arange(1, 4)


def params():
    p = np.array([0.28, 0.16, 0.12, 0.16, 0.28]) / SIZE
    t = np.array([0.60, 0.20, 0.06, 0.05, 0.09]) / SIZE
    return p[COUNT], t[DIST], np.array([0.55, 0.4])


def split(h):
    x = h[..., 0:1].transpose(0, 1, 3, 2)
    y = np.concatenate((h[..., 1:], np.zeros_like(h[..., 0:1])), axis=3).transpose(
        0, 1, 3, 2
    )
    return x, y


def likelihood(h, strength):
    x, y = split(h)
    v = x * strength[0] + y * strength[1]
    return (1 + v[:, :, :, None, :] * SIGN).prod(-1)


def forward(param, h, start=None):
    p, t, strength = param
    factors = likelihood(h, strength)
    current = p[None, None, :] * np.ones((1, 3, 1)) / 3 if start is None else start
    seq = []
    value = 0.0
    for v in factors.transpose(1, 0, 2, 3):
        mass = current * v
        scale = mass.sum((1, 2), keepdims=True)
        value += np.log(scale).sum()
        post = mass / scale
        seq.append(post)
        current = post @ t
    assert np.allclose(current.sum((1, 2)), 1.0)
    return current, np.stack(seq, 1), factors, value


def update(param, h):
    _, t, _ = param
    forecast, alpha, lik, value = forward(param, h)
    gamma = np.empty_like(alpha)
    weight = np.ones_like(forecast)
    count = np.zeros_like(t)
    for j in range(h.shape[1] - 1, -1, -1):
        joint = weight * alpha[:, j]
        gamma[:, j] = joint / joint.sum((1, 2), keepdims=True)
        if j:
            back = weight * lik[:, j]
            pred = back @ t.T
            z = alpha[:, j - 1]
            normal = (pred * z).sum((1, 2), keepdims=True)
            count += t * ((z / normal).reshape(-1, 16).T @ back.reshape(-1, 16))
            weight = pred / normal
    assert np.isclose(count.sum(), len(h) * (h.shape[1] - 1))
    bins = np.bincount(COUNT, weights=gamma[:, 0].sum((0, 1))) / len(h)
    prior = ((bins + bins[::-1]) / 2 / SIZE)[COUNT]
    step = np.bincount(DIST.ravel(), weights=count.ravel()) / count.sum() / SIZE
    posterior = gamma @ SIGN
    prob = gamma.sum(3, keepdims=True)
    strength = np.array(
        [(posterior * x).sum() / (prob * abs(x)).sum() for x in split(h)]
    ).clip(0.0, 0.999)
    return (prior, step[DIST], strength), value


def fit(h):
    cur = params()
    logs = []
    for _ in range(6):
        cur, val = update(cur, h)
        logs.append(val)
    logs.append(forward(cur, h)[-1])
    assert min(np.diff(logs)) >= -1.0e-7
    return cur


def read(param, current, task):
    signed = current @ SIGN
    effect = np.where(
        (task[:, None, :] != 0) & (task[:, None, :] != MECH[None, :, None]), -1.0, 1.0
    )
    return param[2][0] * (signed * effect).sum(1), current.sum(2)


def variants(h):
    return {
        "bayes": h,
        "onlyp": h * np.array([1, 0, 0]),
        "force": h * np.array([0, 1, 1]),
    }


def infer(param, h, task, isolated=True):
    scores = {}
    mechs = {}
    for key, x in variants(h).items():
        scores[key], mechs[key] = read(param, forward(param, x)[0], task)
    if isolated:
        slots = []
        for i in range(4):
            z = h * np.eye(4)[i, :, None]
            slots.append(read(param, forward(param, z)[0], task)[0][:, i])
        scores["isolated"] = np.stack(slots, 1)
    return scores, mechs


def identify(p, target):
    out = {}
    for k, post in p.items():
        pick = post.round(12).argmax(1) + 1
        accept = post.max(1) >= 0.5
        ok = pick == target
        out[k] = [int(r.sum()) for r in (ok, accept, accept & ok)]
    return out


def train(rng):
    coef, h, q, y = m.train(rng)
    return (coef, fit(h)), h, q, y


def test(model, rng, i):
    w = c.draw(rng, 128, i)
    h = m.evidence(c.record(w))
    prior = m.predict(h, w.task, model[0])
    more, mechs = infer(model[1], h, w.task)
    return {
        "scores": m.grade(w.task, c.query(w), prior | more),
        "cause": identify(mechs, w.direction),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    model, *_ = train(rng)
    return {
        "strength": model[1][2].round(8).tolist(),
        "env": [test(model, rng, i) for i in range(len(c.TEST))],
    }


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
