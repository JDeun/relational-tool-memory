"""Evidence accounting for a joint transition rule that can be replaced between sessions."""

import json
from fractions import Fraction as F
from itertools import product

import numpy as np
import rtm_repair_memodaydory_duskrockwarbler as u
from rtm_repair_memodaydory_mistmeadowdove import ALPHA, b, c, e

SEEDS = range(152101001, 152101005)


def counterexample():
    a = (F(1, 2), F(1, 4), F(1, 4))
    x, y = [tuple(F(i, 5) for i in arr) for arr in ((9, 1, 1), (1, 9, 9))]
    rates = (F(1, 2), F(1, 2), F(1, 4))

    def expert(shared):
        weights = [
            x[i]
            * sum(y[j] * (a[i] * (i == j) if shared else a[i] * a[j]) for j in range(3))
            for i in range(3)
        ]
        return sum(weights), sum(v * r for v, r in zip(weights, rates))

    (z, m), (w, n) = map(expert, [True, False])
    prior = (m + n) / (z + w)
    fixed = (m / z + n / w) / 2
    assert prior > F(7, 15) > fixed
    assert prior - fixed == (z - w) * (m / z - n / w) / (2 * (z + w))
    return [str(j) for j in (z, w, prior, fixed)]


def evidence(v):
    q = v[..., :3] / ALPHA
    return (q[:, 0, :, None] * q[:, 1, None, :]).reshape(len(v), 9)


def transition(r, h):
    return (1 - h) * np.eye(9) + h * r


def update(p, l, r, h, dense=False):
    a = p * l
    z = a.sum(-1, keepdims=True)
    if not np.all(z > 0):
        raise ValueError("impossible observation")
    q = a / z
    return q, q @ transition(r, h) if dense else (1 - h) * q + h * r, np.log(z[:, 0])


def forward(likes, r, h, dense=False):
    p = r
    s = np.zeros(likes.shape[1])
    for l in likes:
        prev = p
        q, p, v = update(p, l, r, h, dense)
        s += v
    return prev, q, p, s


def enumerate_paths(likes, r, h):
    def expand(seq):
        paths = np.array(list(product(range(9), repeat=len(seq))))
        a = seq[0][:, paths[:, 0]] * r[paths[:, 0]]
        for j in range(1, len(seq)):
            start, end = paths[:, j - 1], paths[:, j]
            a *= seq[j][:, end] * np.where(start == end, 1 - h + h * r[end], h * r[end])
        z = a.sum(1)
        q = np.stack([a[:, paths[:, -1] == k].sum(1) for k in range(9)], 1) / z[:, None]
        return q, (1 - h) * q + h * r, np.log(z)

    return (expand(likes[:-1])[1], *expand(likes))


def difference(v):
    q = v[..., :3]
    f = v[..., 3:]
    z = (q[:, 0] * q[:, 1] / ALPHA).sum(1)
    first = (f[:, 0] * q[:, 1] / ALPHA).sum(1)
    second = f[:, 0].sum(1)
    pre = (first + second) / (z + 1)
    post = (first / z + second) * 0.5
    np.testing.assert_allclose(
        pre - post, (z - 1) * (first / z - second) / (2 * (z + 1)), atol=2e-13, rtol=0
    )
    np.testing.assert_allclose(pre, b.normalized(v)[0], atol=2e-13, rtol=0)
    return [
        int(((pre < 7 / 15) & (post >= 7 / 15)).sum()),
        int(((post < 7 / 15) & (pre >= 7 / 15)).sum()),
        float(np.max(abs(pre - post))),
    ]


def trial(s):
    rng = np.random.default_rng(s)
    p = b.Params()
    plan = e.build(p)
    t = b.Tool(rng, (16384, 2), p, 6)
    log, idx = c.execute(t, plan)
    assert t.calls == 6 * 16384
    np.testing.assert_array_equal(c.address(u.unpack(u.pack(log))), idx)
    v = e.moments(plan, idx)
    likes = evidence(v[:128]).reshape(4, 32, 9)
    r = rng.dirichlet(np.ones(9))
    errors = []
    for h in (0.0, 0.15, 1.0):
        exact = enumerate_paths(likes, r, h)
        checks = []
        for dense in (False, True):
            for x, y in zip(forward(likes, r, h, dense), exact):
                checks.append(float(np.max(abs(x - y))))
        assert max(checks) < 2e-12
        errors.append(max(checks))
    return {"different": difference(v), "error": errors}


def study(seeds):
    return {"rational": counterexample(), "runs": [trial(s) for s in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
