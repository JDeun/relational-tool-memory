"""Compare three dynamics on new families after a second switch."""

import json

import numpy as np
import rtm_repair_memodaydory_palepetrel as theory
import rtm_repair_memodaydory_tawnyshear as old

base, g, rates = old.base, old.g, old.rates
SEEDS = range(114501001, 114501005)
RATES = (0.045, 0.115, 0.195, 0.285)
PATHS = (
    (7, 0, 19),
    (9, 22, 16),
    (11, 12, 10),
    (10, 4, 22),
    (22, 18, 14),
    (17, 6, 3),
    (0, 22, 21),
    (3, 15, 2),
    (20, 13, 8),
    (21, 8, 0),
    (22, 5, 9),
    (14, 2, 22),
)
AUX = theory.prepare(old.W)
REDRAW = 1 - 0.45 ** (1 / 16)


def step(s, d, b):
    return theory.step(s, AUX, d, b, REDRAW)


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


def extra(rng, net, k, wires, w, rate):
    dev, obs, bad = base.generate(rng, 16, wires, w, rate)
    e = base.start(rng, dev)
    rec = g.z.execute(dev, e, e.j)
    return dev, obs, bad, rec, g.evidence(net, k, rec, obs)


def samples(rng, net, k, wires, rate):
    train = base.disjoint(rng, wires)
    data = []
    for i in range(24):
        u, v, w = rng.choice(np.arange(23, 35), 3, replace=False)
        a, rows = base.stream(rng, net, k, train, u, v, rate)
        if i % 2:
            rows[2] = extra(rng, net, k, train, w, rate)
        data.append(
            (a, np.vstack([r[-1] for r in rows]), np.concatenate([r[2] for r in rows]))
        )
    return data


def pick(data, grid, fn):
    vals = np.array([fn(data, t) for t in grid])
    d, b, e = grid[vals.round(12).argmin()]
    return {"pair": (d, b), "eps": e}


def train(system, rng, rate):
    return pick(samples(rng, system[3], system[5], system[6], rate), old.GRID, costs)


def trial(seed, rate):
    rng = np.random.default_rng(seed)
    net, rho = g.train(rng)
    k, wires = g.f.kernel(rho), g.links(rng)
    data = samples(rng, net, k, wires, rate)
    params = [
        pick(data, base.GRID, lambda x, t: base.costs(x, t, True)),
        pick(data, old.GRID, old.costs),
        pick(data, old.GRID, costs),
    ]
    tests = [[], []]
    for u, v, w in PATHS:
        a, batches = base.stream(rng, net, k, wires, u, v, rate)
        for j, (mode, mid) in enumerate(
            ((v, batches[2]), (w, extra(rng, net, k, wires, w, rate)))
        ):
            rows = [*batches[:2], mid, batches[3]]
            tests[j].append(
                (
                    a,
                    np.vstack([r[-1] for r in rows]),
                    np.concatenate([r[2] for r in rows]),
                    np.repeat([u, v, mode, u], 16),
                )
            )
    return {
        "params": params,
        "rows": [
            [
                old.grade(test, p, fn)
                for p, fn in zip(params, (g.scan, old.scan, scan), strict=True)
            ]
            for test in tests
        ],
    }


def study(seeds=SEEDS):
    return [trial(s, r) for s, r in zip(seeds, RATES, strict=True)]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
