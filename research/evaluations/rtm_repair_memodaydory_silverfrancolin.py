"""Fit reset and recurrence probabilities using completed causal records only."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_coppermyna as gen

b = gen.b
SEEDS = range(103301001, 103301005)
GRID = list(product([0.0, 0.25, 0.5, 0.75, 1.0], repeat=2))
FIX = (0.25, 0.5)


def reset(p, omega):
    return omega * p + (1 - omega) / 22


def scan(state, old, like, pair):
    h, r = pair
    start = (1 - h) * state + h * reset(old, r)
    all_rows = np.vstack(
        [start, start * np.cumprod(like / like.max(-1, keepdims=True), 0)]
    )
    all_rows /= all_rows.sum(-1, keepdims=True)
    return all_rows[:-1], all_rows[-1]


def hard(rows):
    return np.eye(22)[rows.round(13).argmax(1)]


def sample(net, k, wires, rng, paths):
    out = []
    for i, (u, v) in enumerate(paths):
        old, g = gen.history(rng, wires, u)
        p = gen.prior(net, k, old, g)
        cut = rng.integers(1, 16)
        back = np.where(np.arange(16) < cut, v, u)
        blocks = []
        for mode in (u, v, back if i % 2 else v, u if i % 2 else v):
            dev, obs = gen.draw(rng, 16, wires, mode)
            event = gen.start(rng, dev)
            log = gen.z.execute(dev, event, event.j)
            joint = gen.evidence(net, k, log, obs)
            blocks.append((dev, obs, log, joint))
        out.append((p, blocks))
    return out


def trainpaths(rng):
    choices = [
        q for q in product(range(22), repeat=2) if q[0] != q[1] and q not in gen.PATHS
    ]
    return [choices[i] for i in rng.choice(len(choices), 24, replace=False)]


def fit(series):
    # Forward probabilities with one transition per block, not per probe.
    old = np.stack([t[0] for t in series])
    h, r = np.array(GRID).T[:, :, None, None]
    w = old[None, :, :]
    loss = np.zeros(len(GRID))
    for t in range(4):
        p = (1 - h) * w + h * reset(old[None, :, :], r)
        lk = np.stack([s[1][t][3] for s in series]).prod(1)
        w = p * lk[None]
        loss -= np.log(w.sum(-1)).sum(1)
        w = w / w.sum(-1, keepdims=True)
    return GRID[loss.round(11).argmin()]


def train(net, k, wires, rng):
    return fit(sample(net, k, wires, rng, trainpaths(rng)))


def evaluate(net, k, series, pair, how):
    z = np.zeros(4)
    for p, blocks in series:
        state = p
        for dev, obs, log, like in blocks:
            w, state = scan(state, p, like, pair)
            if how == "hard":
                w = hard(w)
            if how == "ignore":
                w = np.full_like(w, 1 / 22)
            tab = gen.fit.t.tables(k, w @ gen.P, obs)
            loss = -np.log((w * like).sum(-1)).sum()
            z += [*gen.grade(dev, b.decode(net, log, tab)), loss]
    z[-1] /= 64 * len(series)
    return z.tolist()


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = gen.train(rng)
    k = gen.f.kernel(rho)
    wires = gen.links(rng)
    pair = train(net, k, wires, rng)
    series = sample(net, k, wires, rng, gen.PATHS)
    policies = {
        "learn": pair,
        "fixed": FIX,
        "hold": (0.0, 0.0),
        "reset": (1.0, 0.0),
        "ignore": pair,
        "hard": pair,
    }
    return {
        "pair": pair,
        "test": {
            name: evaluate(net, k, series, v, name) for name, v in policies.items()
        },
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
