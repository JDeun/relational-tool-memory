"""Predict incremental value using only independent development replies."""

import json

import numpy as np
import rtm_repair_memodaydory_dewbrookwren as u
import rtm_repair_memodaydory_rainstonechat as net
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(203101001, 203101005)


def features(R, M, obs, prior):
    gate, weights = net.fit(R, M, obs, prior)
    left, right = [net.fit(R, M, u.subset(obs, t, t + 96), prior)[0] for t in (0, 96)]
    _x, row, y = obs
    confidence = np.linalg.norm(gate, axis=1)
    return (
        np.array(
            [
                1.0,
                weights.max(),
                weights[prior],
                weights @ weights,
                confidence.mean(),
                confidence.std(),
                np.linalg.norm(left - right, axis=1).mean(),
                np.mean(y == 0),
                np.unique(row).size / len(M),
                u.p.context(R)[1].mean(),
            ]
        ),
        gate,
        weights,
    )


def brier(R, gate, probe):
    x, row, y = probe
    P = np.sort(R.reshape(len(gate), -1), axis=1)[:, -2:][row]
    s = P.sum(1)
    v = (P[:, 1] - P[:, 0]) * net.apply(x, gate[row])
    return np.mean(
        ((s + v) * 0.5 - (y == 1)) ** 2
        + ((s - v) * 0.5 - (y == -1)) ** 2
        + (1 - s - (y == 0)) ** 2
    )


def develop(rng):
    n = int(rng.choice([36, 60, 100, 140]))
    meta = rng.choice([False, True], (n, 8))
    j = int(rng.integers(8))
    prior = j if rng.random() < 0.7 else int(rng.integers(8))
    P = rng.uniform(0.46, 0.72, n)
    freq = np.stack([rng.multinomial(32, [v, 0.84 - v, 0.16]) for v in P])
    R = ((freq + 0.01) / 32.03).reshape(2, n // 2, 3)
    X = rng.choice([False, True], (768, 6))
    row = rng.integers(n, size=len(X))
    y = rng.random(len(X))
    design = net.design(X)
    u0, u1 = rng.choice(np.arange(1, 42), 2, replace=False)
    a0 = rng.uniform(0.35, 0.82)
    group = meta[row, j]
    signal = np.where(
        group,
        (a0 - 0.6) * design[:, u0] + 0.55 * design[:, u1],
        a0 * design[:, u0] + (0.94 - a0) * design[:, u1],
    )
    reply = np.where(
        y < (0.84 + (2 * P[row] - 0.84) * signal) / 2, 1, np.where(y < 0.84, -1, 0)
    )
    obs = (X, row, reply)
    f, early, _ = features(R, meta, u.subset(obs, 0, 192), prior)
    late = net.fit(R, meta, u.subset(obs, 0, 384), prior)[0]
    test = u.subset(obs, 384, None)
    return f, brier(R, early, test) - brier(R, late, test)


def train(seed):
    rng = u.stream(seed + 50, 11)
    data = [develop(rng) for _ in range(64)]
    X, y = map(np.array, zip(*data))
    fit = X[:48]
    avg = fit.mean(0)
    avg[0] = 0.0
    std = fit.std(0).clip(0.05)
    std[0] = 1.0
    Z = (X - avg) / std
    coef = np.linalg.solve(
        Z[:48].T @ Z[:48] + 5 * np.eye(Z.shape[1]), Z[:48].T @ y[:48]
    )
    threshold = float(np.median(Z[48:] @ coef))
    return avg, std, coef, threshold


def worth(f, state):
    avg, std, coef, cut = state
    value = float(((f - avg) / std) @ coef)
    return value > cut, value


def prepare(seed, k, history, state):
    prior, _ = u.past(seed, k)
    R, F, M, law, ask, audit = u.circuit(seed, k)
    obs = u.collect(seed, R, ask)
    f, early, p0 = features(R, M, u.subset(obs, 0, 192), prior)
    use, gain = worth(f, state)
    late, p1 = net.fit(R, M, obs, prior)
    mid, _ = net.fit(R, M, u.subset(obs, 0, 288), prior)
    gate = late if use else early
    w = p1 if use else p0
    z = net.apply(F, gate)
    ctrl = [net.apply(F, v) for v in (late, early, mid)]
    fresh = u.discover(R, M, obs if use else u.subset(obs, 0, 192))
    pack, info, check = u.bundle(
        R,
        F,
        law,
        history,
        z,
        ctrl,
        lambda: audit(z, prior, int(w.argmax()), fresh),
        384 if use else 192,
    )
    info["gain"] = [int(use), round(gain * 1e6), round(state[3] * 1e6)]
    return pack, info, check


def trial(seed, k, trained, n=256, state=None):
    if state is None:
        state = train(seed - 100 * k)

    def method(z, i, history):
        return prepare(z, i, history, state)

    return u.p.i.study_one(seed, k, trained, n, method, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    state = train(seed)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, state=state) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
