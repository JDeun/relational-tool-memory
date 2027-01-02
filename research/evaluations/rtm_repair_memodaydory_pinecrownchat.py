"""Two contexts, two linked sources and four new possible answers per device."""

import json
from typing import NamedTuple

import numpy as np

SEEDS = range(157401001, 157401005)
CASES = range(8)
STATES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint8)


class Model(NamedTuple):
    low: float
    high: float
    switch: float


class Log(NamedTuple):
    mode: np.ndarray
    left: np.ndarray
    right: np.ndarray
    side: np.ndarray
    request: np.ndarray
    reply: np.ndarray


class Target(NamedTuple):
    mode: np.ndarray
    left: np.ndarray
    right: np.ndarray
    reset: bool


class World:
    def __init__(self, seed, n, k):
        rng = np.random.default_rng(seed)
        shape = (9, 2 * n)
        prob = {2: 0.5, 3: 0.2}.get(k, 0.8)
        source = rng.integers(2, size=2 * n, dtype=np.uint8)
        swap = rng.random(2 * n) < prob
        mode = rng.integers(2, size=shape, dtype=np.uint8)
        if k == 1:
            mode[:8] = 0
            mode[8] = 1
        side = source ^ (mode * swap)
        if k in (4, 5):
            side[8] = rng.integers(2, size=2 * n, dtype=np.uint8)
        truth = rng.integers(4, size=shape, dtype=np.uint8)

        def report(p):
            offset = (rng.random(shape) >= p) * rng.integers(
                1, 4, size=shape, dtype=np.uint8
            )
            return (truth + offset) % 4

        up = report(0.78)
        copy = rng.random(shape) < (0.25 if k == 7 else 0.55)
        down = np.where(copy, up, report(0.42))
        left = np.where(side, down, up)
        right = np.where(side, up, down)
        self.x = Target(mode[8], left[8], right[8], k in (4, 6))
        self.answer = truth[8]
        self.origin = side[8]
        self.obs = (mode[:8], left[:8], right[:8])
        self.pick = rng.integers(2, size=(8, 2 * n), dtype=np.uint8)
        self.random = rng.integers(4, size=(8, 2 * n), dtype=np.uint8)
        self._source = side[:8]
        self._copy = copy[:8]
        self._error = rng.random((8, 2 * n)) < (0.2 if k == 7 else 0.1)
        self.calls = 0

    def intervene(self, j, side, req):
        self.calls += len(req)
        follows = ((self._source[j] == side) & self._copy[j]) ^ self._error[j]
        other = np.where(side, self.obs[1][j], self.obs[2][j])
        return np.where(follows, req, other)

    def record(self, action="active"):
        _, x, y = self.obs
        original = np.where(self.pick, x, y)
        q = {"active": (original + 1) % 4, "passive": original, "random": self.random}[
            action
        ]
        response = np.stack([self.intervene(j, self.pick[j], q[j]) for j in range(8)])
        return Log(*self.obs, self.pick, q, response)


def flags(log):
    old = np.where(log.side, log.left, log.right)
    return log.left == log.right, old != log.request, log.reply == log.request


def edit(log):
    data = log.reply.copy()
    other = np.where(log.side[0], log.left[0], log.right[0])
    data[0] = np.where(data[0] == log.request[0], other, log.request[0])
    return log._replace(reply=data)


def counts(log):
    agree, distinct, follow = flags(log)
    good = agree & distinct
    code = 4 * log.mode + 2 * log.side + follow
    return np.stack([(good & (code == j)).sum(0) for j in range(8)], 1).reshape(
        -1, 2, 2, 2
    )


def evidence(model, stats):
    # log likelihood of origin=left vs origin=right, one per context
    low, high, _ = model
    lr = np.log([(1 - high) / (1 - low), high / low])
    return (stats[:, :, 0] - stats[:, :, 1]) @ lr


def replay(model, log):
    agree, distinct, follow = flags(log)
    ll = np.zeros((len(log.mode[0]), 4))
    for j in range(8):
        side = STATES[:, log.mode[j]].T
        high = (side == log.side[j, :, None]) & agree[j, :, None]
        p = np.where(high, model.high, model.low)
        ll += np.where(
            distinct[j, :, None], np.log(np.where(follow[j, :, None], p, 1 - p)), 0
        )
    return np.exp(ll - ll.max(1, keepdims=True))


def factors(ll):
    return np.exp(ll @ (1.0 - STATES.T) - np.maximum(ll, 0).sum(1, keepdims=True))


def post(like, switch):
    ratio = np.array([1 - switch, switch, switch, 1 - switch])
    prob = like * ratio
    return prob / prob.sum(1, keepdims=True)


def fit(seed, n=8192):
    world = World(seed + 10000, n, 0)
    log = world.record()
    agree, _, follow = flags(log)
    low = float(np.clip(follow[~agree].mean(), 0.001, 0.48))
    high = float(np.clip(2 * follow[agree].mean() - low, low + 0.001, 0.999))
    like = factors(evidence(Model(low, high, 0.5), counts(log)))
    switch = 0.5
    for _ in range(32):
        p = post(like, switch)
        switch = float((1 + p[:, 1:3].sum()) / (2 + len(p)))
    assert world.calls == 16 * n
    return Model(low, high, switch)


def trust(x, p):
    if x.reset:
        return np.zeros(len(x.mode))
    score = (p @ (1.0 - 2 * STATES.astype(float)))[np.arange(len(x.mode)), x.mode]
    return np.where(abs(score) <= 1e-12, 0.0, score)


def margin(model, log, x):
    return trust(x, post(factors(evidence(model, counts(log))), model.switch))


def choose(x, r):
    return np.where(r < 0, x.right, x.left)


def hits(x):
    left, right = x.reshape(-1, 2).T
    return [int(a.sum()) for a in (left, right, left & right)]


def score(y, ref, pred):
    def events(v):
        x, z = (v == y).reshape(-1, 2).T
        return np.stack([x, z, x & z])

    base = events(ref)
    ans = events(pred)
    return [
        ans.sum(1).tolist(),
        (base & ~ans).sum(1).tolist(),
        (~base & ans).sum(1).tolist(),
    ]


def trial(seed, k, model, n=2048):
    world = World(seed, n, k)
    x = world.x
    log = world.record()
    like = factors(evidence(model, counts(log)))
    weights = post(like, model.switch)
    full = post(replay(model, log), model.switch)
    err = float(abs(full - weights).max())
    assert err < 2e-12
    roles = {
        "memory": trust(x, weights),
        "direct": trust(x, full),
        "independent": trust(x, post(like, 0.5)),
        "flip": trust(x, post(like, 1.0)),
        "same": trust(x, post(like, 0.0)),
    }
    for method in ("random", "passive"):
        roles[method] = margin(model, world.record(method), x)
    assert world.calls == 48 * n
    pred = {a: choose(x, d) for a, d in roles.items()}
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    return {
        "error": err,
        "scores": {
            key: score(world.answer, pred["memory"], v) for key, v in pred.items()
        },
        "origin": {
            key: int(((v < 0) == world.origin).sum()) for key, v in roles.items()
        },
    }


def batch(seed):
    model = fit(seed)
    return [model, [trial(seed + k * 100, k, model) for k in CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
