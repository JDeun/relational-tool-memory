"""Feasibility with and without knowledge of a second read."""

import json

import numpy as np

SEEDS = range(110101001, 110101009)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def slots(rows):
    return 2 * (3 - np.linalg.matrix_rank(rows))


def check():
    I = np.eye(3)
    a = I[0:1]
    return [
        int(slots(v))
        for v in (
            a,
            I[:2],
            np.vstack([a, 2 * a]),
            np.vstack([a, I]),
            np.vstack([a, I[:2]]),
        )
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    shape = (128, 4)

    def rand(d):
        return rng.normal(size=shape + d)

    q, p = unit(rand((3,))), unit(rand((3,)))
    s = rand((3, 2))
    keys = unit(rand((3, 3)))
    beta = rng.uniform(0.02, 0.78, (*shape, 3))
    values = rand((3, 2))
    F = np.broadcast_to(np.eye(3), (*shape, 3, 3))

    def advance(h, j):
        k = keys[:, :, j, :, None]
        return h + beta[:, :, j, None, None] * k @ (
            values[:, :, j, None, :] - k.swapaxes(-2, -1) @ h
        )

    for j in range(3):
        k = keys[:, :, j, :, None]
        F = (np.eye(3) - beta[:, :, j, None, None] * k @ k.swapaxes(-2, -1)) @ F
    g = (p[..., None, :] @ F)[..., 0, :]

    def test(n):
        e = n[..., None] * rand((1, 2))
        h, y = s, s + e
        for j in range(3):
            h, y = advance(h, j), advance(y, j)
        return [
            float(np.max(abs(q[..., None, :] @ e))),
            float(abs(y - h - F @ e).max()),
            abs(p[..., None, :] @ (y - h)).max((-1, -2)),
        ]

    def pair(x, y):
        return np.stack((x, y), -2)

    one, two, many = (
        slots(v).sum(1)
        for v in (q[..., None, :], pair(q, g), np.concatenate((q[..., None, :], F), -2))
    )
    assert np.all((one == 16) & (two == 8) & (many == 0))
    a, b, leak = test(unit(np.cross(q, rand((3,)))))
    c, d, ok = test(unit(np.cross(q, g)))
    err = max(a, b, c, d, float(ok.max()))
    assert err < 1.0e-10
    return {
        "dims": [int(t[0]) for t in (one, two, many)],
        "leak": int((leak > 1.0e-10).sum()),
        "error": err,
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
