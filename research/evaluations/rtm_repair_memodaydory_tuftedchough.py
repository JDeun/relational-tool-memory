"""Factor latent tool rules and direction changes without seeing the query condition."""

import json

import numpy as np

SEEDS = range(65001001, 65001009)
CASES = ((0, 0.1), (0.125, 0.1), (0.375, 0.1), (0.125, 0.25))
RULE = np.array(
    [[((i & j).bit_count() ^ (i >> 3)) & 1 for j in range(8)] for i in range(16)]
)
BITS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def panel(rng, e, b):
    r, noise = CASES[e]
    target = rng.integers(1, 8, size=b)
    x = rng.integers(7, size=(b, 22))
    x += x >= target[:, None]
    x = np.column_stack((x, np.zeros(b, int)))
    rule = RULE[rng.integers(16, size=b)]
    truth = rule[np.arange(b), target]
    direction = np.empty((b, 7), int)
    direction[:, 0] = rng.random(b) < 0.25
    for i in range(1, 7):
        direction[:, i] = direction[:, i - 1] ^ (rng.random(b) < r)
    y = np.take_along_axis(rule, x, axis=1) ^ (rng.random(x.shape) < noise)
    y[:, 16:22] ^= direction[:, :6]
    y[:, 22] ^= direction[:, 5]
    a, b = truth ^ direction[:, 5], truth ^ direction[:, 6]
    return (x[:, :22], y[:, :22], target), (y[:, 22], 2 * a + b, direction[:, 5])


def extra(data, check):
    x, y, t = data
    return np.column_stack((x, np.zeros(len(x), int))), np.column_stack((y, check)), t


def prior(data):
    x, y, _ = data
    diff = RULE.T[x] ^ y[:, :, None]
    errors = diff[:, :16].sum(1)[:, None]
    r, e = np.array(CASES).T[:, :, None]
    return diff, r[None], e[None], e[None] ** errors * (1 - e[None]) ** (16 - errors)


def solve(data, mode="full"):
    x, _y, t = data
    diff, r, e, mass = prior(data)
    if mode == "top":
        j = mass.sum(1).argmax(1)
        mass = mass * (np.arange(16) == j[:, None, None])
    if mode == "static":
        r = 0 * r
    a, b = 0.75 * mass, 0.25 * mass
    for i in range(16, x.shape[1]):
        if 16 < i < 22:
            a, b = a * (1 - r) + b * r, b * (1 - r) + a * r
        if mode == "old" or (mode == "last" and i < 21):
            continue
        j = 37 - i if mode == "backward" and i < 22 else i
        w = np.where(diff[:, None, j], e, 1 - e)
        a, b = a * w, b * (1 - w)
    v = RULE.T[t][:, None]
    z, o = np.where(v, b, a), np.where(v, a, b)
    p = np.stack([z * (1 - r), z * r, o * r, o * (1 - r)], -1).sum((1, 2))
    return p / p.sum(1, keepdims=True)


def models(data):
    return {
        k: solve(data, k) for k in ("full", "static", "last", "old", "backward", "top")
    }


def decide(p):
    return np.column_stack([(p @ BITS) > 0.5 + 1.0e-12, p.round(12).argmax(1)]).astype(
        int
    )


def score(key, pre, post):
    _, y, turned = key
    answer = np.column_stack([BITS[y], y])
    scores = {}
    for k, p in pre.items():
        a = decide(p) == answer
        b = decide(post[k]) == answer
        scores[k] = np.r_[
            a.sum(0),
            b.sum(0),
            (b & ~a).sum(0),
            (a & ~b).sum(0),
            np.bincount(2 * turned + a[:, 2], minlength=4),
            np.bincount(2 * turned + b[:, 2], minlength=4),
        ].tolist()
    return scores


def evaluate(rng, e, b=128):
    data, key = panel(rng, e, b)
    pre = models(data)
    post = models(extra(data, key[0]))
    return score(key, pre, post)


def study(seeds=SEEDS):
    def run(rng):
        return [evaluate(rng, e) for e in range(4)]

    return [run(np.random.default_rng(seed)) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
