"""Dense replay against an exact diagonal plus components implementation."""

import json
from fractions import Fraction as Q

import numpy as np

SEEDS = range(110301001, 110301009)


def oracle():
    m = [Q(2, 3), Q(1, 3)]
    a = [
        [((Q(3, 4) if i == j else 0) + Q(1, 8)) * m[i] for j in range(2)]
        for i in range(2)
    ]
    out = []
    for v in ((1, Q(1, 2)), (Q(1, 2), 1)):
        x = [b * l for row in a for b, l in zip(row, v, strict=True)]
        out.append([str(sum(x)), *[str(y / sum(x)) for y in x]])
    return out


def init(p):
    z = np.empty((len(p), 0))
    return p, z, z


def matrix(t):
    d, u, v = t
    return np.diag(d) + u @ v.T


def advance(t, ell, h, r, w):
    d, u, v = t
    m = d + u @ v.sum(0)
    start = (1 - h) * (d + v @ u.sum(0)) + h * (r * m + (1 - r) * w)
    z = start @ ell
    if h == 1:
        u, v = u[:, :0], v[:, :0]
    d = ((1 - h) * d + h * r * m) * ell / z
    u = (1 - h) * u
    if h * (1 - r):
        u = np.column_stack((u, h * (1 - r) * m))
        v = np.column_stack((v, w))
    return (d, u / z, v * ell[:, None]), start, z


def compare(p, likes, h, r, w):
    t = init(p)
    state = np.diag(p)
    errors = []
    for row in likes:
        m = state.sum(1)
        b = (1 - h) * state + h * (r * np.diag(m) + (1 - r) * np.outer(m, w))
        t, start, z = advance(t, row, h, r, w)
        mass = b * row
        state = mass / mass.sum()
        errors.extend(
            [
                float(abs(start - b.sum(0)).max()),
                float(abs(z - mass.sum())),
                float(abs(state - matrix(t)).max()),
            ]
        )
    assert max(errors) < 1e-10
    return t, max(errors)


def trial(seed):
    rng = np.random.default_rng(seed)
    p, w = rng.dirichlet(np.ones(35), size=2)
    rows = rng.uniform(0.55, 1.45, (64, 35))
    new = rows.copy()
    new[:16] = new[:16, ::-1]
    h, r = rng.uniform(0.01, 0.22, 2)
    before, x = compare(p, rows, h, r, w)
    after, y = compare(p, new, h, r, w)
    for evidence, ref in [(rows, before), (new, after)]:
        a = compare(p, evidence, h, r, w)[0]
        assert all(np.array_equal(i, j) for i, j in zip(a, ref, strict=True))
    assert not np.allclose(matrix(before), matrix(after))
    return {
        "error": max(x, y),
        "columns": before[1].shape[1],
        "size": [35 + 70 * n for n in (1, 16, 17, 32, 64)],
        "exact": oracle(),
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
