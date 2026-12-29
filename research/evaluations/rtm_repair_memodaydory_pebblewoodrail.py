"""Train which relation to use with independent downstream readouts."""

import json
from itertools import combinations
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_firbanklark as base
from rtm_repair_memodaydory_firbanklark import a, d, net, u

SEEDS = range(204301001, 204301005)
PAIRS = list(combinations(range(8), 2))


def augment(M):
    return np.column_stack([M, *[M[:, i] ^ M[:, j] for i, j in PAIRS]])


original = u.circuit


def circuit(seed, k, old=False, regime=None):
    R, F, M, law, ask, check = original(seed, k, old, regime)
    if old or (seed + k - 1) % 4 != 2:
        return R, F, M, law, ask, check
    _, col = u.stream(seed, 4).choice(8, size=2, replace=False)
    side = int(u.stream(seed, 18).choice([j for j in range(8) if j != col]))
    idx = 8 + PAIRS.index(tuple(sorted([int(col), side])))
    M = M.copy()
    M[:, col] ^= M[:, side]

    def audit(z, prior, chosen, fresh):
        v = check(z, prior, chosen, fresh)
        v[8] = int(chosen == idx)
        v[9] = int(fresh == idx)
        return v

    return R, F, M, law, ask, audit


def options(R, F, M, obs, prior):
    full = augment(M)

    def fit(mat, j):
        gate, w = net.fit(R, mat, obs, j)
        y = net.apply(F, gate)
        return y, np.pad(w, (0, 36 - len(w)))

    alt = [fit(M, prior), fit(full, prior), fit(full, None)]
    fixed = fit(M[:, [prior]], None)
    fixed[1][0] = 0.0
    fixed[1][prior] = 1.0
    alt.append(fixed)
    values = np.stack([z for z, _ in alt])
    weights = np.stack([w for _, w in alt])
    w = weights[2]
    features = np.array(
        [
            1.0,
            w[prior],
            w.max(),
            w[8:].sum(),
            w @ w,
            abs(values[0] - values[2]).mean(),
            abs(values[3] - values[2]).mean(),
            np.mean(obs[2] == 0),
        ]
    )
    return features, values, weights


def development(rng):
    size = int(rng.choice([36, 60, 100, 140]))
    M = rng.choice([False, True], (size, 8))
    prior = int(rng.integers(8))
    idx = int(rng.choice([prior, int(rng.integers(36)), int(rng.integers(8, 36))]))
    P = rng.uniform(0.48, 0.76, size)
    R = (np.stack([rng.multinomial(32, [p, 0.84 - p, 0.16]) for p in P]) + 0.01) / 32.03
    Y = rng.choice([False, True], (384 + 512, 6))
    row = rng.integers(size, size=len(Y))
    sign = 1.0 - 2.0 * augment(M)[row, idx]
    design = net.design(Y)
    first, second = rng.choice(np.arange(1, 42), 2, replace=False)
    t = rng.uniform(0.35, 0.85)
    signal = np.where(
        sign > 0,
        t * design[:, first] + (0.92 - t) * design[:, second],
        -0.32 * design[:, first] + 0.60 * design[:, second],
    )
    # Predicted and actual tool reports share row names. A public report is a separate choice.
    q = (0.84 + (2 * P[row] - 0.84) * signal) * 0.5
    y = rng.random(len(row))
    resp = np.where(y < q, 1, np.where(y < 0.84, -1, 0))
    r = row[:384]
    names = np.where(resp == 1, 0, np.where(resp == -1, 1, 2))
    ordered = np.argsort(-R, axis=1, kind="stable")
    observed = (names[:384] == ordered[r, 0]).astype(int) - (
        names[:384] == ordered[r, 1]
    ).astype(int)
    obs = Y[:384], r, observed
    # Map held-out contexts to their fitted source rows rather than reusing labels.
    full = augment(M)
    v = Y[384:]
    h = row[384:]
    R = R.reshape(2, size // 2, 3)
    feat, _, _ = options(R, Y[:size], M, obs, prior)
    src = R.reshape(-1, 3)[h]
    ids = np.argsort(-src, axis=1, kind="stable")[:, :2]
    top, second = np.take_along_axis(src, ids, axis=1).T
    tool = rng.uniform(0.50, 1.0, len(h))
    istool = rng.random(len(h)) < tool
    true_tool = names[384:]
    truth = np.where(istool, true_tool, 3)
    hits = []
    for matrix, j in [(M, prior), (full, prior), (full, None), (M[:, [prior]], None)]:
        coeff = net.fit(R, matrix, obs, j)[0]
        z = net.apply(v, coeff[h])
        left = (top + second + (top - second) * z) * 0.5
        prob = np.empty((len(v), 3))
        np.put_along_axis(
            prob,
            ordered[h],
            np.column_stack([left, top + second - left, 1 - top - second]),
            axis=1,
        )
        prob *= tool[:, None]
        pred = np.column_stack([prob, 1 - tool]).argmax(1)
        ok = (pred == truth).reshape(-1, 2)
        hits.append(ok.mean() + ok.all(1).mean())
    return feat, np.array(hits) - hits[0]


def train(seed):
    rng = u.stream(seed + 50, 17)
    X, Y = map(np.stack, zip(*(development(rng) for _ in range(64))))
    mean = X.mean(0)
    mean[0] = 0
    scale = X.std(0).clip(0.05)
    scale[0] = 1.0
    Z = (X - mean) / scale
    return mean, scale, np.linalg.solve(Z.T @ Z + 8.0 * np.eye(X.shape[1]), Z.T @ Y)


def chooser(state):
    mean, scale, beta = state

    def apply(seed, k, R, F, M, obs, prior):
        feat, vals, weights = options(R, F, M, obs, prior)
        pred = ((feat - mean) / scale) @ beta
        idx = int(pred.argmax())
        alt = dict(zip(("eight", "both", "ignore", "fixedprior"), vals, strict=True))
        extra = {"policy": [int(i == idx) for i in range(4)]}
        return vals[idx], weights[idx], u.discover(R, augment(M), obs), alt, extra

    return apply


def trial(seed, k, trained, n, state):
    with patch.object(u, "circuit", circuit):
        return base.study_one(seed, k, trained, n, chooser(state))


def batch(seed):
    trained = a.c.fit(seed + 50)
    state = train(seed)
    return [
        list(d.WIDTH),
        [trial(seed + 100 * k, k, trained, 256, state) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
