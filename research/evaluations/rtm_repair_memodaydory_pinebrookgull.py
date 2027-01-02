"""Fit two active effects without seeing the physical row boundaries."""

import json

import numpy as np
import rtm_repair_memodaydory_ashwaterjay as i
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_snowridgechat as l
from rtm_repair_memodaydory_pineduskfinch import a, d
from rtm_repair_memodaydory_willowdawntern import stream, swap, tables, wiring

SEEDS = range(200901001, 200901005)


def design(bits):
    return np.column_stack([np.ones(len(bits)), i.model.design(bits)])


def site(seed, k, regime=None, strength=0.86, mix=0.63):
    R, law = m.observed(seed + 12000, k, 32, 0.16)
    F = np.random.default_rng(seed + 19000).choice(
        [False, True], size=(*R.shape[:2], 6)
    )
    size = F.size // 6
    rank = (l.ranks(R).ravel() + 0.5) / size
    regime = (seed - 1 + k) % 4 if regime is None else regime
    key, proxy = wiring(seed)
    j = stream(seed, 7).choice([r for r in range(6) if r not in (key, proxy)])
    rev = (
        (rank > 0.27)
        if regime == 1
        else ((rank > 0.23) & (rank < 0.61) if regime == 2 else np.zeros(size, bool))
    )

    def signal(bits, row):
        x = 1.0 - 2.0 * bits
        mix0 = mix * x[:, key] + (1.0 - mix) * x[:, proxy] * x[:, j]
        return (
            np.ones(len(row))
            if regime == 3
            else (1.0 - 2.0 * rev[row]) * strength * mix0
        )

    base = law.reshape(size, -1)
    inv = swap(law).reshape(size, -1)

    def dist(bits, row):
        q = (1.0 - signal(bits, row)[:, None]) * 0.5
        return base[row] + q * (inv[row] - base[row])

    labels = np.argsort(-R.reshape(size, -1), axis=-1, kind="stable")[:, :2]
    draw = stream(seed, 8)

    def ask(bits, row):
        prob = dist(bits, row)
        u = draw.random(len(bits))
        col = (prob.cumsum(1) < u[:, None]).sum(1)
        return (col == labels[row, 0]).astype(int) - (col == labels[row, 1]).astype(int)

    def score(estimate):
        truth = signal(F.reshape(-1, 6), np.arange(size))
        return [int(regime == r) for r in range(4)] + [
            int((np.sign(estimate) != np.sign(truth)).sum()),
            size,
            int(np.rint(1e6 * np.square(estimate - truth).sum())),
        ]

    return R, F, dist(F.reshape(-1, 6), np.arange(size)).reshape(R.shape), ask, score


def context(R):
    freq = np.sort(R.reshape(-1, R.shape[-1]), axis=1)
    return (l.ranks(R).ravel() + 0.5) / len(freq), freq[:, -1] - freq[:, -2]


def collect(seed, R, ask, n=384):
    rng = stream(seed, 10)
    bits = rng.choice([False, True], size=(n, 6))
    row = rng.integers(R.shape[0] * R.shape[1], size=n)
    return bits, row, ask(bits, row)


def sparse(beta, top):
    out = np.zeros_like(beta)
    idx = np.argsort(-abs(beta), kind="stable")[:top]
    out[idx] = beta[idx]
    return out


def fit(R, F, obs, blocks=3, top=2):
    bits, row, y = obs
    rank, gap = context(R)
    x = design(bits) * gap[row, None]
    dest = design(F.reshape(-1, 6))
    group = (blocks * rank).astype(int)
    z = np.empty(len(rank))
    for j in range(blocks):
        take = group[row] == j
        b = x[take]
        beta = np.linalg.solve(b.T @ b + 3.0 * np.eye(x.shape[1]), b.T @ y[take])
        z[group == j] = dest[group == j] @ sparse(beta, top)
    return np.clip(z, -1.0, 1.0)


def branches(R, history):
    return m.layer(R, history[1][0]), m.layer(R, history[1][1])


def route(left, right, z):
    q = (1.0 - z.reshape(left.shape[:2]))[..., None] * 0.5
    return (1.0 - q) * left + q * right


def pack(R, F, law, history, score, z, z0, z1):
    L, H = branches(R, history)
    _, other = tables(R, F, history, None)
    other.update(
        complete=route(L, H, z0), complement=route(L, H, z1), reference=route(L, H, -z)
    )
    return (
        (route(L, H, z), law, other),
        {"probe": [0, 384, int((abs(z) > 0.5).sum()), len(z)]},
        lambda: score(z),
    )


def prepare(seed, k, history):
    R, F, law, ask, score = site(seed, k)
    obs = collect(seed, R, ask)
    return pack(
        R,
        F,
        law,
        history,
        score,
        fit(R, F, obs),
        fit(R, F, obs, 1),
        fit(R, F, obs, 3, 1),
    )


def trial(seed, k, trained, n=256):
    return i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
