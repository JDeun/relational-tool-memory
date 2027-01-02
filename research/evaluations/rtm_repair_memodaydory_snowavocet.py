"""Certify only a strict margin. Ties use the original full computation."""

import json
from fractions import Fraction as Q

import numpy as np
import rtm_repair_memodaydory_orangelark as gen

SEEDS = range(106501001, 106501009)
W = gen.env.m.W
PAD = 1.0e-9


def parts(a, n):
    idx = np.argsort(-abs(a), axis=1, kind="stable")[:, :n]
    val = np.take_along_axis(a, idx, 1)
    left = np.maximum(abs(a).sum(1) - abs(val).sum(1), 0)
    return 1 + np.einsum("nk,nkj->nj", val, W[idx]), left


def bounds(q, t, rest):
    r = rest[:, None] * (q[:, None] @ abs(t))[:, 0]
    return r, 0.935 * r.sum(-1) / 8


def rank(values, first, delta):
    allow = np.arange(8)[None] // 2 != first[:, None] // 2
    v = np.where(allow, values, -np.inf)
    j = v.argmax(1)
    gap = v.max(1)[:, None] - v
    safe = (gap > 2 * delta[:, None] + PAD) & allow
    return j, safe.sum(1) == 5, safe.sum(1)


def exact():
    # With two disjoint pair constraints, dropping their product can yield negative mass.
    x = Q(4, 5)
    partial = 1 - 2 * x
    full = partial + x * x
    # Reach equality of the absolute-value bound on deterministic responses.
    r = Q(1, 20)
    difference = Q(935, 1000) * 4 * r / 8
    return [str(v) for v in (partial, full, difference)]


def trial(seed):
    rng = np.random.default_rng(seed)
    n = 128
    q = rng.dirichlet(np.ones(96), n)
    t = rng.uniform(-1.0, 1.0, (n, 96, 4))
    resp = rng.dirichlet(np.ones(3), (n, 8, 96)).transpose(0, 1, 3, 2)
    first = rng.integers(8, size=n)
    a = rng.dirichlet(np.full(11, 0.16), n) * 0.92 * rng.choice([-1, 1], (n, 11))

    def evaluate(density):
        post = q * density[:, gen.d.U]
        answers = (post[:, None] @ t)[:, 0]
        terms = (post[:, None] * resp.reshape(n, 24, 96)) @ t
        return (
            answers,
            0.935 * abs(terms.reshape(n, 8, 3, 4)).sum((2, 3)) / 8,
            post.sum(1),
        )

    all_y, all_u, total = evaluate(1 + a @ W)
    truth = (all_y / total[:, None]).round(12) >= 0
    action = np.where(
        np.arange(8)[None] // 2 != first[:, None] // 2,
        (0.4675 + all_u / total[:, None]).round(12),
        -np.inf,
    ).argmax(1)
    out = []
    for k in (0, 4, 8, 10):
        f, r = parts(a, k)
        y, u, _ = evaluate(f)
        e, d = bounds(q, t, r)
        assert (abs(y - all_y) <= e + 1e-13).all() and (
            abs(u - all_u) <= d[:, None] + 1e-13
        ).all()
        safe = abs(y) > e + PAD
        j, ok, counts = rank(u, first, d)
        assert np.array_equal((y >= 0)[safe], truth[safe]) and np.array_equal(
            j[ok], action[ok]
        )
        out.append([int(safe.sum()), int(ok.sum()), int(counts.sum())])
    return out


def study(seeds=SEEDS):
    return {"exact": exact(), "rows": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
