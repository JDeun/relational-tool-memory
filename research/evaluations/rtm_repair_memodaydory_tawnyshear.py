"""Restrict a departure to one persistent alternative until return."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_whitesiskin as base

g = base.g
SEEDS = range(113701001, 113701005)
GRID = list(product((0.4, 0.8), (0.0, 0.4, 0.8), g.LEVELS))
W = g.before.FAMILY
I = np.arange(35)
OFF = (1 - np.eye(35)) * W / (1 - W[:, None])


def rates(pair):
    return tuple(1 - (1 - t) ** (1 / 16) for t in pair)


def step(s, d, b):
    home = s[..., I, I]
    away = s.sum(-1) - home
    out = (1 - b) * s + (d * home[..., None]) * OFF
    out[..., I, I] = (1 - d) * home + b * away
    return out


def scan(state, like, pair, eps):
    d, b = rates(pair)
    loss = 0.0
    pred = []
    for row in (16 * (1 - eps)) * like + eps:
        q = step(state, d, b)
        pred.append(q.sum(0))
        state = q * row
        mass = state.sum()
        loss -= np.log(mass)
        state /= mass
    return np.array(pred), state, float(loss)


def costs(data, param):
    h, r, e = param
    state = np.stack([g.reset(base.initial(old, e), 35) for old, _, _ in data])
    likes = 16 * (1 - e) * np.stack([row[1] for row in data]) + e
    a, b = rates((h, r))
    score = 0.0
    for row in likes.transpose(1, 0, 2):
        state = step(state, a, b)
        state *= row[:, None]
        mass = state.sum((1, 2))
        score -= np.log(mass).sum()
        state /= mass[:, None, None]
    return float(score)


def learn(rng, net, k, wires, rate):
    pool = [
        p for p in product(range(35), repeat=2) if p[0] != p[1] and p not in base.PATHS
    ]
    train = base.disjoint(rng, wires)
    data = [
        base.sample(rng, net, k, train, *pool[i], rate)
        for i in rng.choice(len(pool), 24, replace=False)
    ]

    def pick(grid, fn):
        vals = np.array([fn(data, t) for t in grid])
        h, r, e = grid[vals.round(12).argmin()]
        return {"pair": (h, r), "eps": e}

    return [
        pick(base.GRID, lambda data, t: base.costs(data, t, True)),
        pick(GRID, costs),
    ]


def grade(test, params, fn):
    delays = []
    counts = [0, 0, 0, 0]
    loss = 0.0
    brier = 0.0
    e = params["eps"]
    for old, like, bad, mode in test:
        u = mode[0]
        p, _, l = fn(g.reset(base.initial(old, e), 35), like, params["pair"], e)
        loss += l
        brier += ((g.risk(p, like, e) - bad) ** 2).sum()
        hit = p[:, 22] > 0.5
        counts = [
            a + int(b)
            for a, b in zip(
                counts,
                (
                    (hit & (mode != 22)).sum(),
                    (mode != 22).sum(),
                    (hit & (mode == 22)).sum(),
                    (mode == 22).sum(),
                ),
                strict=True,
            )
        ]
        back = np.flatnonzero(p[48:].argmax(1) == u)
        delays.append(int(back[0]) if len(back) else 16)
    return [float(loss / 768), float(brier / 768), *counts, sum(delays)]


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    net, rho = g.train(rng)
    k, wires = g.f.kernel(rho), g.links(rng)
    params = learn(rng, net, k, wires, rate)
    tests = [[], []]
    for u, v in base.PATHS:
        w = rng.choice([t for t in range(35) if t not in (u, v)])
        old, batches = base.stream(rng, net, k, wires, u, v, rate)
        dev, obs, bad = base.generate(rng, 16, wires, w, rate)
        e = base.start(rng, dev)
        rec = g.z.execute(dev, e, e.j)
        extra = (dev, obs, bad, rec, g.evidence(net, k, rec, obs))
        for j, (mode, mid) in enumerate(((v, batches[2]), (w, extra))):
            rows = [*batches[:2], mid, batches[3]]
            tests[j].append(
                (
                    old,
                    np.vstack([r[-1] for r in rows]),
                    np.concatenate([r[2] for r in rows]),
                    np.repeat([u, v, mode, u], 16),
                )
            )
    return {
        "params": params,
        "rows": [
            [grade(test, p, fn) for p, fn in zip(params, (g.scan, scan), strict=True)]
            for test in tests
        ],
    }


def study(seeds=SEEDS):
    return [trial(s, r) for s, r in zip(seeds, base.RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
