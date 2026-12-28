"""Nonlinear devices, sealed incidents and sensor information exposed by actions."""

import json
from typing import NamedTuple

import numpy as np

SEEDS = range(65401001, 65401009)
ATTR = ((np.arange(32)[:, None] >> np.arange(5)) & 1) * 2.0 - 1


class View(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    targets: np.ndarray
    events: np.ndarray


class Device(NamedTuple):
    rule: np.ndarray
    cause: np.ndarray
    original: np.ndarray
    draw: np.ndarray
    error: tuple


def values(rule, x):
    return np.take_along_axis(rule, x, axis=1)


def fire(rule, cause, family, x):
    local = (x % 2) == family[:, None]
    return values(rule, x) ^ ((cause[:, None] == 2) | ((cause[:, None] == 1) & local))


def sense(z, draw, errors):
    fp, fn = errors
    return z ^ (draw < np.where(z, fn, fp))


def panel(rng, e, b):
    row = np.arange(b)
    phase = np.sin(rng.normal(size=(b, 5)) @ ATTR.T)
    index = rng.normal(size=(b, 5)) @ ATTR.T + rng.normal(0, 0.4, size=(b, 1))
    index += phase * (0.25, 0.55, 0.9, 1.25)[e]
    if e == 3:
        index += rng.normal(size=(b, 1)) * ATTR[:, 2] * ATTR[:, 4]
    rule = (index > 0).astype(int)
    order = rng.random((b, 2, 16)).argsort(2) * 2 + np.arange(2)[None, :, None]
    family = rng.integers(2, size=b)
    ask = rng.integers(2, size=b)
    target = order[row[:, None], ask[:, None] ^ np.arange(2), 0]
    anchors = order[row[:, None], family[:, None] ^ np.arange(2), 1]
    rest = order[:, :, 2:].reshape(b, -1)
    more = np.take_along_axis(rest, rng.random(rest.shape).argsort(1)[:, :18], 1)
    x = np.column_stack((anchors, more))
    old = values(rule, x)
    state = rng.integers(2, size=b)
    w = 0.44 if e == 3 else 0.30
    p = np.array([[0.92 - w, w, 0.08], [0.08, w, 0.92 - w]])[state]
    p = 0.94 * p + 0.06 * rng.dirichlet(np.ones(3), size=b)
    cause = (rng.random((b, 1)) > p.cumsum(1)).sum(1).clip(max=2)
    original = fire(rule, cause, family, anchors[:, :1])[:, 0]
    a_error = (0.10, 0.14) if e == 3 else (0.05, 0.20)
    b_error = (0.20, 0.05) if e == 3 else (0.13, 0.08)
    audit = old[:, 0] ^ sense(original ^ old[:, 0], rng.random(b), a_error)
    sealed = Device(rule, cause, audit, rng.random(b), b_error)
    seq = []
    for _ in range(8):
        gap = rng.random(b) < 0.35
        service = rng.random(b) < 0.20
        extra = np.where(gap, 0.27, 0.04) if e == 3 else 0.18
        rate = (0.01, 0.04, 0.12, 0.025)[e] + gap * 0.15 + service * extra
        state = state ^ (rng.random(b) < rate)
        bit = sense(state, rng.random(b), (0.18, 0.12) if e == 3 else (0.1, 0.2))
        seq.append(np.column_stack((gap, service, bit)))
    assert not (x[:, :, None] == target[:, None, :]).any()
    return View(x, old, target, np.stack(seq, 1)), sealed


def probe(obs, device, actions):
    x, y = obs.x, obs.y
    i = np.flatnonzero(actions == 1)
    assert actions.shape == (len(x),) and np.isin(actions, [0, 1]).all()
    result = np.empty(len(x), int)
    a = actions == 0
    result[a] = device.original[a] ^ y[a, 0]
    if len(i):
        b = fire(device.rule[i], device.cause[i], x[i, 0] % 2, x[i, 1:2])[:, 0]
        result[i] = sense(b ^ y[i, 1], device.draw[i], device.error)
    return result


def target(obs, device):
    return fire(device.rule, device.cause, obs.x[:, 0] % 2, obs.targets)


def design(ids, quad):
    u = ATTR[ids]
    if quad:
        i, j = np.triu_indices(5, 1)
        u = np.concatenate((u, u[..., i] * u[..., j]), 2)
    return np.concatenate([u, np.ones_like(u[:, :, :1])], 2)


def regression(obs, quad=False):
    x = design(obs.x, quad)
    q = design(obs.targets, quad)
    t = x.transpose(0, 2, 1)
    y = obs.y * 2.0 - 1
    beta = np.linalg.solve(t @ x + 2 * np.eye(x.shape[2]), t @ y[:, :, None])
    return (q @ beta)[:, :, 0]


def infer(obs):
    a = regression(obs)
    b = regression(obs, True)
    d = ATTR[obs.targets] @ ATTR[obs.x].transpose(0, 2, 1)
    rank = (-d).argsort(2, kind="stable")
    v = np.take_along_axis(obs.y[:, None, :] * 2.0 - 1, rank, 2)
    return {
        "one": v[:, :, 0],
        "five": v[:, :, :5].mean(2),
        "constant": v.mean(2),
        "linear": a,
        "quad": b,
        "blend": (a + b) / 2,
    }


def trial(rng, e, b=128):
    obs, z = panel(rng, e, b)
    pre = infer(obs)
    actions = np.zeros(b, int)
    assert np.array_equal(probe(obs, z, actions), probe(obs, z, actions))
    a = probe(obs, z, 1 - actions)
    assert a.shape == (b,) and (obs.x[:, 0] % 2 != obs.x[:, 1] % 2).all()
    key = values(z.rule, obs.targets)
    out = {}
    for name, pred in pre.items():
        hit = (pred > 1.0e-12) == key
        out[name] = np.r_[
            hit.sum(0),
            hit.all(1).sum(),
            *[hit[obs.targets % 2 == i].sum() for i in (0, 1)],
        ].tolist()
    return out


def study(seeds=SEEDS):
    def run(rng):
        return [trial(rng, e) for e in range(4)]

    return [run(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
