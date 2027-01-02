"""Store the sixteen posterior masses inside four rank-two writable planes."""

import json
from fractions import Fraction as Q

import numpy as np

SEEDS = range(118701001, 118701009)


def norm(p):
    z = p.sum(1, keepdims=True)
    if np.any(z <= 0) or not np.all(np.isfinite(z)):
        raise ValueError("no posterior")
    return p / z


def marg(v):
    return v.reshape(-1, 6, 16).sum(1)


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def spread(v, u, p):
    return (v.reshape(-1, 6, 16) * ratio(p, u)[:, None, :]).reshape(-1, 96)


class Plane:
    def __init__(self, s, q):
        self.clean = s
        self.s = s.copy()
        i = np.arange(len(s))[:, None]
        j = np.arange(4)[None, :]
        p = np.abs(q).argmax(2)
        self.at = i, j, p
        self.rows = i[:, :, None], j[:, :, None], (p[:, :, None] + np.array([1, 2])) % 3
        v = q[self.at]
        self.r = np.divide(
            q[self.rows],
            v[:, :, None],
            out=np.zeros_like(q[self.rows]),
            where=v[:, :, None] != 0,
        )

    def read(self):
        return self.s[self.rows].reshape(-1, 16)

    def write(self, p):
        target = p.reshape(-1, 4, 2, 2)
        delta = target - self.s[self.rows]
        self.s[self.at] -= (self.r[:, :, :, None] * delta).sum(2)
        self.s[self.rows] = target

    def update(self, v, prior=None, prev=None):
        u = marg(v)
        if prev is None:
            nextp = self.read() * u
        elif np.any((prev == 0) & (u > 0)):
            if prior is None:
                raise ValueError("need original prior")
            nextp = prior * u
        else:
            nextp = self.read() * ratio(u, prev)
        self.write(norm(nextp))
        return spread(v, u, self.read()), u

    def undo(self):
        self.s[:] = self.clean


def exact(a, b, w):
    f = [sum(a[j::16]) for j in range(16)]
    g = [sum(b[j::16]) for j in range(16)]
    mass = [Q(w[j] * f[j]) for j in range(16)]
    z = [m * Q(y, x) for m, x, y in zip(mass, f, g, strict=True)]
    den = sum(z)
    y = [Q(b[i] * w[i % 16], den) for i in range(96)]
    assert y == [z[i % 16] * Q(b[i], g[i % 16]) / den for i in range(96)]
    return np.array(list(map(float, y)))


def trial(seed):
    rng = np.random.default_rng(seed)
    n = 128
    s = rng.normal(size=(n, 4, 3, 2))
    q = rng.normal(size=(n, 4, 3))
    q[::8, 0] = 0
    q[1::8, 2] *= 1.0e-20
    nextq = rng.normal(size=q.shape)
    a = rng.integers(1, 16, (n, 96))
    b = a * rng.integers(1, 10, (n, 96))
    w = rng.integers(1, 20, (n, 16))
    direct = np.stack(
        [exact(*v) for v in zip(a.tolist(), b.tolist(), w.tolist(), strict=True)]
    )
    p = Plane(s, q)
    p.write(norm(w))
    e = []

    def compare():
        e.append(float(abs(((p.s - s) * q[:, :, :, None]).sum(2)).max()))

    compare()
    first, u = p.update(norm(a))
    compare()
    wrong = norm(marg(first) * marg(norm(b)))
    both, _ = p.update(norm(b), norm(w), u)
    compare()
    e.append(float(abs(both - direct).max()))
    bad = abs(wrong - marg(both)).max(1) > 1.0e-10
    leak = abs(((p.s - s) * nextq[:, :, :, None]).sum(2)).max((1, 2)) > 1.0e-10
    p.undo()
    assert np.array_equal(s, p.s) and max(e) < 1.0e-10
    return {"error": max(e), "counts": [int(bad.sum()), int(leak.sum())]}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
