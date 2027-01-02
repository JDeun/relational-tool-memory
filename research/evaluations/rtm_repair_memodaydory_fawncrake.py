"""Joint filtering of original and current laws. Learn from completed records only."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_ivorydipper as gen

SEEDS = range(106901001, 106901007)
GRID = list(product((0.0, 0.25, 0.5, 0.8), (0.0, 0.5, 1.0)))


def reset(w, k):
    return np.diag(w[:k] / w[:k].sum())


def shift(state, pair):
    h, r = pair
    mass = state.sum(1)
    return (1 - h) * state + h * (
        (1 - r) * mass[:, None] / len(mass) + r * np.diag(mass)
    )


def prior(state, like, pair):
    start = shift(state, pair)
    prod = np.cumprod(16 * like[:, : len(state)], axis=0)
    pred = np.vstack([np.ones(len(state)), prod[:-1]]) * start.sum(0)
    pred /= pred.sum(1, keepdims=True)
    return np.pad(pred, ((0, 0), (0, 35 - len(state))))


def update(state, like, pair):
    start = shift(state, pair)
    end = start * np.prod(16 * like[:, : len(state)], axis=0)
    evidence = end.sum()
    return end / evidence, float(-np.log(evidence))


def sample(net, k, wires, rng, paths):
    result = []
    for u, v in paths:
        log, g = gen.history(rng, wires, u)
        w = gen.prior(net, k, log, g)
        likes = []
        cut = rng.integers(1, 16)
        for stage in (u, v, np.where(np.arange(16) < cut, v, u), u):
            dev, obs = gen.draw(rng, 16, wires, stage)
            e = gen.start(rng, dev)
            rec = gen.z.execute(dev, e, e.j)
            likes.append(gen.evidence(net, k, rec, obs))
        result.append((w, likes))
    return result


def loss(series, k, pair):
    score = 0.0
    for w, rows in series:
        state = reset(w, k)
        for like in rows:
            state, nll = update(state, like, pair)
            score += nll
    return float(score / (64 * len(series)))


def paths(rng):
    available = [
        p for p in product(range(35), repeat=2) if p[0] != p[1] and p not in gen.PATHS
    ]
    return [available[i] for i in rng.choice(len(available), 24, replace=False)]


def train(net, k, wires, rng):
    s = sample(net, k, wires, rng, paths(rng))

    def fit(n):
        return GRID[np.argmin(np.array([loss(s, n, p) for p in GRID]).round(13))]

    return {"pair": fit(35), "single": fit(22)}


def calibrate(system, rng):
    return train(system[3], system[5], system[6], rng)


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = gen.train(rng)
    k, wires = gen.f.kernel(rho), gen.links(rng)
    params = train(net, k, wires, rng)
    test = sample(net, k, wires, rng, gen.PATHS)
    pair = params["pair"]
    scores = {
        "joint": loss(test, 35, pair),
        "single": loss(test, 22, params["single"]),
        "fixed": loss(test, 35, (0.25, 0.5)),
        "no_return": loss(test, 35, (pair[0], 0.0)),
        "stay": loss(test, 35, (0.0, 0.0)),
        "null": 0.0,
    }
    mass = []
    for w, sequence in test:
        state = reset(w, 35)
        rows = []
        for like in sequence:
            p = prior(state, like, pair)
            state, score = update(state, like, pair)
            assert abs(score + np.log((p * 16 * like).sum(1)).sum()) < 1.0e-10
            row = state.sum(0)
            rows.append(
                [
                    float(row[:22].sum()),
                    float(row[22]),
                    float(row[23:].sum()),
                    float(state.trace()),
                ]
            )
        mass.append(rows)
    return {"params": params, "scores": scores, "mass": mass}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
