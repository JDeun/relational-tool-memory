"""Learn which recorded source attribute controls the transfer of two simultaneous effects."""

import json

import numpy as np
import rtm_repair_memodaydory_coppermeadowchat as rank
import rtm_repair_memodaydory_pinebrookgull as p
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d
from rtm_repair_memodaydory_willowdawntern import stream, swap, wiring

SEEDS = range(202501001, 202501005)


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
    j = j1 if mode == 2 else j0

    def signal(bits, row):
        h = attr[row, j]
        x = 1.0 - 2.0 * bits
        g = x[:, u]
        h2 = x[:, v] * x[:, w]
        if mode == 3:
            return (0.9 - 1.8 * h) * g * h2
        if mode == 1:
            return np.where(h, 0.67 * g - 0.21 * h2, 0.22 * g - 0.71 * h2)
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


def collect(seed, R, ask, n=384, child=10):
    rng = stream(seed, child)
    X = rng.choice([False, True], size=(n, 6))
    row = rng.integers(R.shape[0] * R.shape[1], size=n)
    return X, row, ask(X, row)


def subset(obs, start, end):
    return tuple(t[start:end] for t in obs)


def discover(R, attr, obs):
    bits, row, y = obs
    gap = p.context(R)[1][row]
    x = p.design(bits)
    tags = 1.0 - 2.0 * attr[row]
    corr = tags.T @ ((gap * y)[:, None] * x)
    return int(np.argmax(np.sort(np.square(corr), axis=1)[:, -2:].sum(1)))


def fit(R, attr, obs, j, keep=2):
    bits, row, y = obs
    x = p.design(bits) * p.context(R)[1][row, None]
    if j is None:
        group = np.zeros(len(attr), bool)
    else:
        group = attr[:, j]
    weights = []
    for side in (False, True):
        take = group[row] == side
        z = x[take]
        beta = np.linalg.solve(z.T @ z + 3.0 * np.eye(z.shape[1]), z.T @ y[take])
        weights.append(p.sparse(beta, keep))
    return np.stack(weights)[group.astype(int)]


def predict(F, gate):
    return np.clip((gate * p.design(F.reshape(-1, 6))).sum(1), -1.0, 1.0)


def past(seed, k):
    R, _, meta, _, ask, _ = circuit(seed, k, True)
    events = collect(seed, R, ask, 768, 6)
    return discover(R, meta, events), events


def bundle(R, F, law, history, z, ctrl, check, used=384):
    L, H = p.branches(R, history)
    _, rest = p.tables(R, F, history, None)
    rest.update(
        {
            name: p.route(L, H, v)
            for name, v in zip(
                ("complete", "complement", "reference"), ctrl, strict=True
            )
        }
    )
    return (
        (p.route(L, H, z), law, rest),
        {"probe": [768, used, int((abs(z) > 0.5).sum()), len(z)]},
        check,
    )


def prepare(seed, k, history):
    prior, _events = past(seed, k)
    R, F, meta, law, ask, audit = circuit(seed, k)
    obs = collect(seed, R, ask)
    fresh = discover(R, meta, obs)
    z, now, flat = [predict(F, fit(R, meta, obs, j)) for j in (prior, fresh, None)]
    return bundle(
        R,
        F,
        law,
        history,
        z,
        (now, flat, rank.fit(R, F, obs)),
        lambda: audit(z, prior, prior, fresh),
    )


def trial(seed, k, trained, n=256):
    return p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
