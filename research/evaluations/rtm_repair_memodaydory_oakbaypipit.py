"""Asymmetric report laws, direction evidence and targets beyond the reported pair."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_plainsnowfinch as a
from rtm_repair_memodaydory_plainsnowfinch import q

SEEDS = range(160701001, 160701005)
SIZE = (4, 6, 8, 12)
TOL = 1.0e-12


class Channel(NamedTuple):
    src: np.ndarray
    dst: np.ndarray
    copy: float
    noise: float
    switch: float


def law(k):
    return Channel(
        np.array([0.52, 0.38, 0.1]),
        np.array([0.46, 0.16, 0.38] if k >= 4 else [0.46, 0.08, 0.46]),
        0.4,
        0.1,
        0.8,
    )


def norm(z):
    return z / z.sum(-1, keepdims=True)


def vector(size, abc):
    z = np.zeros(size)
    z[[0, 1, -1]] = abc
    return z


def matrix(m, size):
    # Axes are right minus left, source direction and truth minus left.
    s = vector(size, m.src)
    t = vector(size, m.dst)
    gap = np.arange(size)[:, None]
    y = np.arange(size)
    single = s[(-y) % size] * ((1 - m.copy) * t[(gap - y) % size] + m.copy * (gap == 0))
    reverse = s[(gap - y) % size] * (
        (1 - m.copy) * t[(-y) % size] + m.copy * (gap == 0)
    )
    return np.stack([single, reverse], 1)


class World:
    def __init__(self, rng, n, size, m):
        shape = (9, 2 * n)
        self.size = size
        side = rng.integers(2, size=2 * n)
        switch = rng.random(2 * n) < m.switch
        mode = rng.integers(2, size=shape)
        origin = side ^ (mode * switch)
        truth = rng.integers(size, size=shape)

        def report(p):
            return (truth + rng.choice([0, 1, -1], size=shape, p=p)) % size

        src = report(m.src)
        clone = rng.random(shape) < m.copy
        dst = np.where(clone, src, report(m.dst))
        left = np.where(origin, dst, src)
        right = np.where(origin, src, dst)
        self.x = q.Target(mode[-1], left[-1], right[-1], False)
        self.answer = truth[-1]
        self.obs = mode[:8], left[:8], right[:8]
        self._origin = origin[:8]
        self._copy = clone[:8]
        self._error = rng.random((8, 2 * n)) < m.noise
        self.pick = rng.integers(2, size=(8, 2 * n))
        self.random = rng.integers(size, size=(8, 2 * n))
        self.calls = 0

    def record(self, arm="flip"):
        self.calls += self.pick.size
        _, l, r = self.obs
        other = np.where(self.pick, l, r)
        req = {"flip": (other + 1) % self.size, "stay": other, "random": self.random}[
            arm
        ]
        follows = ((self.pick == self._origin) & self._copy) ^ self._error
        return q.Log(*self.obs, self.pick, req, np.where(follows, req, other))


def terms(m, mat, log):
    size = len(mat)
    agree, distinct, follow = q.flags(log)
    v = mat.sum(2)
    obs = v[(log.right - log.left) % size]
    base = np.log(obs[:, :, 0] / obs[:, :, 1])
    hi = m.noise + (1 - 2 * m.noise) * m.copy / v[0, 0]
    extra = np.where(follow, np.log(hi / m.noise), np.log((1 - hi) / (1 - m.noise)))
    return base + np.where(distinct & agree, (1.0 - 2.0 * log.side) * extra, 0.0)


def stats(log, ll):
    return np.column_stack([np.where(log.mode == j, ll, 0).sum(0) for j in (0, 1)])


def prob(m, x, stat):
    z = q.post(q.factors(stat), m.switch)
    return (1 + q.trust(x, z)) / 2


def rows(mat, x):
    n = len(mat)
    d = (x.right - x.left) % n
    return mat[
        d[:, None, None],
        np.arange(2)[None, :, None],
        (np.arange(n) - x.left[:, None, None]) % n,
    ]


def mix(t, p):
    return norm(p[:, None] * t[:, 0] + (1 - p[:, None]) * t[:, 1])


def vote(s):
    return (s >= s.max(1, keepdims=True) - TOL).argmax(1)


def literal(m, log, x, size):
    # Independent brute force in absolute symbol coordinates and four origin states.
    src = vector(size, m.src)
    dst = vector(size, m.dst)
    y = np.arange(size)

    def mass(left, right):
        l = (left[:, None] - y) % size
        r = (right[:, None] - y) % size
        return src[l] * (m.copy * (l == r) + (1 - m.copy) * dst[r])

    like = np.tile(
        np.array([1 - m.switch, m.switch, m.switch, 1 - m.switch]), (len(x.mode), 1)
    )
    for j in range(8):
        l, r = log.left[j], log.right[j]
        direction = q.STATES[:, log.mode[j]].T
        z = np.where(direction, mass(r, l).sum(1)[:, None], mass(l, r).sum(1)[:, None])
        old = np.where(log.side[j], l, r)
        follow = (old != log.request[j]) & (log.reply[j] == log.request[j])
        copied = (l == r)[:, None] & (direction == log.side[j, :, None])
        joint = m.noise * z + (1 - 2 * m.noise) * m.copy * copied
        like *= np.where(
            (old == log.request[j])[:, None],
            z,
            np.where(follow[:, None], joint, z - joint),
        )
    side = q.STATES[:, x.mode].T
    left = mass(x.left, x.right)
    right = mass(x.right, x.left)
    return norm(
        (
            like[:, :, None] * np.where(side[:, :, None], right[:, None], left[:, None])
        ).sum(1)
    )


def trial(seed, k, n=2048):
    m = law(k)
    size = SIZE[k % 4]
    w = World(np.random.default_rng(seed), n, size, m)
    x = w.x
    mat = matrix(m, size)
    t = rows(mat, x)

    def response(log):
        return prob(m, x, stats(log, terms(m, mat, log)))

    log = w.record()
    p = response(log)
    z = mix(t, p)
    pred = {
        key: vote(mix(t, v))
        for key, v in {
            "memory": p,
            "remove": np.full_like(p, 0.5),
            "invert": 1 - p,
            "stay": response(w.record("stay")),
            "random": response(w.record("random")),
        }.items()
    }
    pred["omit"] = vote(mix(norm(t), p))
    pair = (np.arange(size) == x.left[:, None]) | (np.arange(size) == x.right[:, None])
    pred["pair"] = vote(np.where(pair, z, -1.0))
    err = float(abs(literal(m, log, x, size) - z).max())
    assert err < 2e-12 and w.calls == 48 * n
    outer = ~pair[np.arange(2 * n), pred["memory"]]
    if size >= 6:
        gap = (x.right - x.left) % size
        np.testing.assert_array_equal(outer, (gap == 2) | (gap == size - 2))
        if k < 4:
            np.testing.assert_array_equal(pred["memory"], pred["remove"])
    return a.report(
        w.answer,
        np.ones(2 * n, int),
        pred,
        error=err,
        changed=int((pred["memory"] != pred["remove"]).sum()),
        conflict=int(outer.sum()),
        tied=int((~pair[np.arange(2 * n), w.answer]).sum()),
    )


def batch(seed):
    return [SIZE, [trial(seed + k * 100, k) for k in a.CASES]]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
