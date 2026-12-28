"""Keep posterior mass on an unrestricted cause table as well as compact decompositions."""

import json
import math

import numpy as np
import rtm_repair_memodaydory_seaquail as s

SEEDS = range(63401001, 63401017)
SIZES = (16, 64, 256, 1024)
SIG = np.array([[int(j in s.SETS[a]) for a in range(1, 8)] for j in range(8)])
OPT = np.array(s.BASES) - 1
M = SIG[:, OPT].transpose(1, 0, 2)
GAMMA = np.array([math.lgamma(0.5 + i) - math.lgamma(0.5) for i in range(1025)])


def norm(p):
    return p / p.sum(-1, keepdims=True)


def soft(p):
    return norm(np.exp(p - p.max(1, keepdims=True)))


def models(h):
    n = int(h[0].sum())
    total = GAMMA[h].sum(1) + math.lgamma(4) - math.lgamma(n + 4)
    full = norm(h + 0.5)
    a = h @ SIG
    q = (a + 0.5) / (n + 1)
    scores = GAMMA[a] + GAMMA[n - a] - math.lgamma(n + 1)
    product = scores[:, OPT].sum(-1)
    t = q[:, OPT][:, :, None, :]
    pred = np.where(M[None], t, 1 - t).prod(-1)
    best = pred[np.arange(len(h)), product.round(11).argmax(1)]
    restricted = np.einsum("ij,ijk->ik", soft(product), pred)
    p = soft(np.column_stack((product - np.log(len(OPT)), total)))
    avg = np.einsum("ij,ijk->ik", p[:, :-1], pred) + full * p[:, -1:]
    return np.stack([best, full, restricted, avg], 1), p[:, -1]


def evaluate(h, truth):
    pred, p = models(h)
    q = norm(pred.reshape(len(h), 4, 4, 2))
    y = truth.reshape(len(h), 1, 4, 2)
    yes = q[:, :, :, 1] > 0.5 + 1.0e-12
    acc = np.where(yes, y[:, :, :, 1], y[:, :, :, 0]).sum(-1)
    loss = -(y * np.log(q)).sum((2, 3))
    return np.column_stack([p, acc, loss]).mean(0).round(10).tolist()


def trial(rng, dense):
    if dense:
        y = rng.dirichlet(np.ones(8), size=64)
    else:
        choice = rng.integers(len(OPT), size=64)
        p = rng.uniform(0.1, 0.9, (64, 1, 3))
        y = np.where(M[choice], p, 1 - p).prod(-1)
    h = np.zeros((64, 8), int)
    out = []
    prev = 0
    for n in SIZES:
        h += np.stack([rng.multinomial(n - prev, a) for a in y])
        out.append(evaluate(h, y))
        prev = n
    return out


def study(seeds=SEEDS):
    def both(rng):
        return [trial(rng, b) for b in (False, True)]

    return [both(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
