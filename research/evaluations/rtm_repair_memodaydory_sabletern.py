"""Action ties from three reply moments, distinguishing an informative timeout."""

import json
from fractions import Fraction as Q
from itertools import product

import numpy as np

SEEDS = range(108301001, 108301009)


def exact():
    rows = []
    for a, b, c in product(range(-4, 5), repeat=3):
        x = [Q(u, 16) for u in (a, b, c)]
        total = sum(x)
        chosen = 1 if total >= 0 else -1
        gain = sum(map(abs, x)) - abs(total)
        assert gain == 2 * sum(max(-chosen * v, 0) for v in x)
        assert (gain == 0) == (min(x) >= 0 or max(x) <= 0)
        assert sum(map(abs, x)) == abs(x[1]) + max(abs(x[0] + x[2]), abs(x[0] - x[2]))
        rows.append(gain == 0)
    # Both successful replies point the same way. Timeout can reverse it.
    ex = [Q(1, 4), Q(-1, 4), Q(1, 4)]
    return [len(rows), sum(rows), str(sum(map(abs, ex)) - abs(sum(ex)))]


def detail(post, t, rate, mu):
    n = len(post)
    base = (post[:, None] @ t)[:, 0]
    w = post[:, None] * rate
    a = w @ t
    u = ((np.tile(w, (1, 4, 1)) * mu) @ t).reshape(n, 4, 2, 4)
    same = (abs(u) <= abs(a[:, None])).all(-1)
    idle = abs(base).sum(1)
    group = (abs(base[:, None] - a) + abs(a)).sum(-1)
    extra = np.maximum(0.0, abs(u) - abs(a[:, None])).sum(-1)
    # Match the deployed ordering and addition before rounding.
    full = abs(base[:, None] - a).sum(-1)[:, None] + np.maximum(
        abs(a[:, None]), abs(u)
    ).sum(-1)
    zero = same & ((base[:, None] - a) * a >= 0).all(-1)[:, None]
    return (
        0.935 * (0.5 + full.reshape(n, 8) / 8),
        same.reshape(n, 8),
        zero.reshape(n, 8),
        group,
        extra,
        idle,
    )


def trial(seed):
    rng = np.random.default_rng(seed)
    n = 128
    p = rng.dirichlet(np.ones(96), n)
    t = rng.uniform(-1.0, 1.0, (n, 96, 4))
    rate = rng.random((n, 2, 96))
    mu = rng.uniform(-1, 1, (8, 96))
    u, same, zero, group, more, base = detail(p, t, rate, mu)
    r = np.tile(rate, (1, 4, 1))
    parts = np.stack([r * (1 - mu) / 2, 1 - r, r * (1 + mu) / 2], axis=2)
    m = ((p[:, None] * parts.reshape(n, 24, 96)) @ t).reshape(n, 8, 3, 4)
    exact = 0.935 * (0.5 + abs(m).sum((2, 3)) / 8)
    recon = 0.935 * (0.5 + (group[:, None] + more).reshape(n, 8) / 8)
    err = max(float(abs(u - v).max()) for v in (exact, recon))
    assert err < 1e-12
    assert (abs(u - 0.935 * (0.5 + base[:, None] / 8))[zero] < 1e-12).all()
    for i in range(2):
        masked = np.where(same[:, i::2], u[:, i::2], np.nan)
        for row in masked:
            a = row[~np.isnan(row)]
            assert not len(a) or np.ptp(a) == 0
    return [int(same.sum()), int(zero.sum()), err]


def study(seeds=SEEDS):
    return {"exact": exact(), "rows": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
