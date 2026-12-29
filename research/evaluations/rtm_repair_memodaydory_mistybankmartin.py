"""Same two histories, independent or joint decisions, with exact checks."""

import json
from fractions import Fraction as F

import numpy as np
import rtm_repair_memodaydory_reedharborwren as f
from rtm_repair_memodaydory_reedharborwren import q

SEEDS = range(158401001, 158401005)
A, B, C = 0.57642, 0.12258, 0.081
AGREE = 0.71656
HIGH = 0.1 + 0.8 * 0.55 / AGREE
TRUTH = q.Model(0.1, HIGH, 0.8)
SIGN = 1.0 - 2 * q.STATES.astype(float)
TOL = 1e-12


def rational():
    hi = F(1, 10) + F(4, 5) * F(55, 100) / F(71656, 100000)
    lo = F(1, 10)

    def likelihood(high, repeat, fail):
        x = hi if high else lo
        return x**repeat * (1 - x) ** fail

    weights = []
    for u in (F(1, 5), F(4, 5)):
        for a, b in q.STATES.tolist():
            for c, d in q.STATES.tolist():
                prob = (u if a != b else 1 - u) * (u if c != d else 1 - u) / 8
                prob *= (
                    likelihood(b == 1, 1, 2)
                    * likelihood(a == 0, 5, 0)
                    * likelihood(d == 0, 2, 3)
                    * likelihood(c == 1, 3, 0)
                )
                weights.append((prob, 1 - 2 * b, 1 - 2 * d))
    z = sum(p for p, x, y in weights)
    m, n, k = [
        sum(p * h(x, y) for p, x, y in weights) / z
        for h in (lambda x, y: x, lambda x, y: y, lambda x, y: x * y)
    ]
    score = [
        x * m + y * n + F(150, 227) * x * y * k
        for x, y in [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    ]
    assert z > 0 and m > 0 and n > 0 and score[2] > max(score[:2] + score[3:])
    return list(map(str, [m, n, k, score[2] - score[0]]))


def world(rng, n, low, single):
    t = q.World(rng, n, int(single))
    mode, left, right = t.obs
    flip = mode * low
    t.obs = (mode, np.where(flip, right, left), np.where(flip, left, right))
    t._source = t._source ^ flip
    x = t.x
    flip = x.mode * low
    t.x = x._replace(
        left=np.where(flip, x.right, x.left), right=np.where(flip, x.left, x.right)
    )
    t.origin = t.origin ^ flip
    return t


def like(model, log):
    return q.factors(q.evidence(model, q.counts(log)))


def weights(model, log):
    prior = f.prior(np.array([model.switch, 1 - model.switch]))
    v = (like(model, log) @ prior.T).reshape(-1, 14, 2).prod(1)
    return (v / v.sum(1, keepdims=True)) @ np.stack(
        [np.outer(row, row).reshape(-1) for row in prior]
    ).reshape(2, 16)


def posterior(model, prior, log):
    h = like(model, log)
    p = prior.reshape(-1, 4, 4) * h[::2, :, None] * h[1::2, None, :]
    return p / p.sum((1, 2), keepdims=True)


def moments(p, x):
    u, v = SIGN[:, x.mode].T.reshape(-1, 2, 4).transpose(1, 0, 2)
    return (
        (p.sum(2) * u).sum(1),
        (p.sum(1) * v).sum(1),
        np.einsum("nij,ni,nj->n", p, u, v),
    )


def coefficients(x):
    d = x.left != x.right
    base = np.where(d, B, A)
    scale = np.where(d, C, 0.0)
    return base, scale


def decide(p, x):
    m, n, k = moments(p, x)
    r = np.column_stack([m, n]).ravel()
    ind = q.choose(x, np.where(abs(r) <= TOL, 0, r))
    ax = np.where(m < -TOL, -1.0, 1.0)
    ay = np.where(n < -TOL, -1.0, 1.0)
    both = (x.left != x.right).reshape(-1, 2).all(1)
    bad = both & (np.minimum(abs(m), abs(n)) + C / B * ax * ay * k < -TOL)
    ax[bad & (abs(m) <= abs(n))] *= -1
    ay[bad & (abs(n) < abs(m))] *= -1
    ans = q.choose(x, np.column_stack([ax, ay]).ravel())
    return ans, ind, bad, both & (abs(m) > TOL) & (abs(n) > TOL)


def literal(p, x):
    # Conditional probabilities of all sixteen answer pairs from the same history.
    s = q.STATES[:, x.mode].T
    left = x.left[:, None]
    right = x.right[:, None]
    up = np.where(s, right, left)
    down = np.where(s, left, right)
    y = np.arange(4)
    mass = np.where(up[..., None] == y, 0.78, 0.22 / 3) * (
        0.55 * (up == down)[..., None]
        + 0.45 * np.where(down[..., None] == y, 0.42, 0.58 / 3)
    )
    mass /= mass.sum(2, keepdims=True)
    return (mass[::2].swapaxes(1, 2) @ p) @ mass[1::2]


def trial(seed, k, n=2048):
    rng = np.random.default_rng(seed)
    low = rng.integers(2, size=n, dtype=np.uint8)
    peers = world(rng, 7 * n, np.repeat(low, 14), k % 2)
    t = world(rng, n, np.repeat(low, 2), k >= 2)
    p = posterior(TRUTH, weights(TRUTH, peers.record()), t.record())
    assert t.calls + peers.calls == 128 * n
    x = t.x
    joint, ind, bad, strict = decide(p, x)
    raw = literal(p, x)

    def score(v):
        return raw[np.arange(n), v[::2], v[1::2]]

    err = max(
        float(abs(raw.max((1, 2)) - score(joint)).max()),
        float(abs(raw.sum((1, 2)) - 1).max()),
    )
    assert err < 2e-12
    if k >= 2:
        assert not np.any(strict & bad)
    diff = score(joint) - score(ind)
    return {
        "stats": [
            n,
            int(strict.sum()),
            int(bad.sum()),
            int((bad & strict).sum()),
            float(diff.sum()),
            float(diff @ diff),
        ],
        "error": err,
        "scores": {
            key: q.score(t.answer, joint, v)
            for key, v in {"memory": joint, "single": ind}.items()
        },
    }


def study(seeds):
    return {
        "proof": rational(),
        "data": [[trial(s + 100 * k, k) for k in range(4)] for s in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
