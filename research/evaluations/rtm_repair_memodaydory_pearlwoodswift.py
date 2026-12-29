"""Select independent attribute interactions with successive ridge gains."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_hillbanksnipe as q
import rtm_repair_memodaydory_rainstonechat as net
import rtm_repair_memodaydory_rowanlakeswift as joint
from rtm_repair_memodaydory_coralbrooklark import a, d, m, u
from rtm_repair_memodaydory_willowdawntern import stream, swap, wiring

SEEDS = range(206101001, 206101005)


def circuit(seed, k, old=False, regime=None):
    if regime is None:
        regime = (seed + k - 1) % 4
    R, law = m.observed(seed + (6000 if old else 12000), k, 32, 0.16)
    n = R.shape[0] * R.shape[1]
    F = np.random.default_rng(seed + (10000 if old else 19000)).choice(
        [False, True], size=(n, 6)
    )
    attr = stream(seed, 2 if old else 3).choice([False, True], size=(n, 8))
    u, v = wiring(seed)
    w = stream(seed, 7).choice([j for j in range(6) if j not in (u, v)])
    j0, j1 = stream(seed, 4).choice(8, size=2, replace=False)
    mode = 0 if old else regime
    j = j0
    extra = stream(seed, 20)
    third = int(extra.choice([i for i in range(8) if i not in (j0, j1)]))
    other = int(extra.choice([i for i in range(6) if i not in (u, v, w)]))

    def signal(bits, row):
        h = attr[row, j]
        x = 1.0 - 2.0 * bits
        g = x[:, u]
        h2 = x[:, v] * x[:, w]
        b = 1.0 - 2.0 * attr[row, j1]
        c = 1.0 - 2.0 * attr[row, third]
        if mode == 3:
            return (
                0.39 * (1.0 - 2.0 * h) * g + 0.33 * b * h2 + 0.24 * c * b * x[:, other]
            )
        if mode == 2:
            return 0.42 * (1.0 - 2.0 * h) * g + 0.32 * b * h2 + 0.22 * c * x[:, other]
        if mode == 1:
            return 0.51 * (1.0 - 2.0 * h) * g + 0.43 * b * h2
        return np.where(h, -0.21 * g + 0.65 * h2, 0.70 * g + 0.24 * h2)

    base = law.reshape(n, -1)
    inv = swap(law).reshape(n, -1)

    def dist(bits, row):
        q = (1.0 - signal(bits, row)[:, None]) * 0.5
        return base[row] + q * (inv[row] - base[row])

    labels = np.argsort(-R.reshape(n, -1), axis=1, kind="stable")[:, :2]
    draw = stream(seed, 5 if old else 8)

    def ask(bits, row):
        prob = dist(bits, row)
        col = (prob.cumsum(1) < draw.random(len(bits))[:, None]).sum(1)
        return (col == labels[row, 0]).astype(int) - (col == labels[row, 1]).astype(int)

    def audit(z, prior, chosen, fresh):
        truth = signal(F, np.arange(n))
        return [int(mode == r) for r in range(4)] + [
            int((np.sign(z) != np.sign(truth)).sum()),
            n,
            int(np.rint(1e6 * np.square(z - truth).sum())),
            int(prior == j0),
            int(chosen == j),
            int(fresh == j),
        ]

    return (
        R,
        F.reshape(*R.shape[:2], 6),
        attr,
        dist(F, np.arange(n)).reshape(R.shape),
        ask,
        audit,
    )


def matrix(X, M):
    return (
        np.column_stack([np.ones(len(M)), 1.0 - 2.0 * M])[:, :, None]
        * net.design(X)[:, None, :]
    ).reshape(len(M), -1)


def pursuit(X, y):
    rhs = X.T @ y
    mass = (X[:, 0] @ X[:, 0]) + 3.0
    # Conditional gain of adding a column to a model with ridge coefficient 3.
    chosen = []
    out = []
    for _ in range(3):
        if chosen:
            B = X[:, chosen]
            G = B.T @ B + 3.0 * np.eye(len(chosen))
            cross = B.T @ X
            reduced = rhs - rhs[chosen] @ np.linalg.solve(G, cross)
            den = mass - (cross * np.linalg.solve(G, cross)).sum(0)
            assert den.min() > 2.999999
            gain = reduced**2 / den
        else:
            gain = rhs**2 / mass
        gain[chosen] = -np.inf
        chosen.append(int(gain.argmax()))
        B = X[:, chosen]
        slope = np.linalg.solve(B.T @ B + 3.0 * np.eye(len(chosen)), rhs[chosen])
        out.append((np.array(chosen), slope))
    return out


def predict(support, bits, M):
    ids, weights = support
    tags = np.column_stack([np.ones(len(M)), 1.0 - 2.0 * M])
    return ((tags[:, ids // 42] * net.design(bits)[:, ids % 42]) @ weights).clip(
        -1.0, 1.0
    )


def choose(seed, k, R, F, meta, obs, prior):
    X, row, y = obs
    M = joint.c.b.augment(meta)
    gap = u.p.context(R)[1][row]
    matrix0 = matrix(X, M[row]) * gap[:, None]
    options = pursuit(matrix0, y)
    bits = F.reshape(-1, 6)
    one, two, three = [predict(s, bits, M) for s in options]
    levels = joint.paired(R, M, obs)
    paired = joint.predict(F, M, prior, levels, "mix")[0]
    baseline = net.apply(F, net.fit(R, meta, obs, prior)[0])
    group = options[-1][0] // 42
    weight = np.bincount(group, weights=abs(options[-1][1]), minlength=37)[1:]
    if weight.max() == 0.0:
        weight = np.zeros(37)
        weight[-1] = 1.0
    stats = {
        "terms": [
            int(np.count_nonzero(group)),
            len(set(group) - {0}),
            int((group > 8).sum()),
            int(np.sum(group == prior + 1)),
        ]
    }
    return (
        three,
        weight,
        u.discover(R, meta, obs),
        {"firstterm": one, "twoterm": two, "paired": paired, "eight": baseline},
        stats,
    )


def trial(seed, k, trained, n=256):
    with patch.object(u, "circuit", circuit):
        return q.study_one(seed, k, trained, n, chooser=choose)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
