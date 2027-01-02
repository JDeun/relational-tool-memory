"""Timed device changes, independent local exceptions and delayed confirmations."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_garnetthrush as g

s, r, c, d, w = g.s, g.r, g.c, g.d, g.s.w
SEEDS = range(71301001, 71301009)
TRAIN = np.array([[0, 0], [0, 0.10], [0.15, 0], [0.10, 0.05]])
TEST = np.array(
    [[0, 0], [0, 0.12], [0.16, 0], [0.12, 0.06], [0, 0], [0, 0], [0.18, 0.10]]
)
T = 8


class Log(NamedTuple):
    view: w.g.View
    action: np.ndarray
    reading: np.ndarray
    arrived: np.ndarray
    confirmed: np.ndarray


class Device(NamedTuple):
    past: Log
    query: w.g.View


def balanced(rng, n, env):
    size = 44 * n + 200
    while True:
        view, z = w.panel(rng, env, size)
        key = r.slot(view)
        ids = [np.flatnonzero(key == i) for i in range(4)]
        if min(map(len, ids)) >= (T + 1) * n:
            break
        size *= 2
    ix = np.stack([j[: (T + 1) * n].reshape(n, T + 1) for j in ids], 1).ravel()
    return s.take(view, ix), s.take(z, ix)


def direction(shared, local):
    return np.cumsum(shared[:, None, :] ^ local, axis=2) % 2


def draw(rng, n, mode=None):
    o, z = balanced(rng, n, 3 if mode == 6 else 0)
    params = (
        TRAIN[rng.integers(4, size=n)] if mode is None else np.tile(TEST[mode], (n, 1))
    )
    shared = rng.random((n, T + 1)) < params[:, 0, None]
    local = rng.random((n, 4, T + 1)) < params[:, 1, None, None]
    flips = direction(shared, local)
    start = rng.integers(3, 7, size=n)
    shifted = np.repeat(
        (np.arange(1, T + 2) >= start[:, None])[:, None], 4, axis=1
    ).ravel()
    noise = np.where(shifted & (mode == 4), 0.36, 0.03)
    seq = o.events.copy()
    seq[:, :, 2] ^= flips.reshape(-1, 1)
    seq[:, :, 2] ^= rng.random(seq.shape[:2]) < noise[:, None]
    o = o._replace(events=seq)
    ix = np.arange(len(o.x)).reshape(-1, T + 1)
    h = ix[:, :T].ravel()
    q = ix[:, T]
    diff = ((o.targets ^ w.align(o)) & 4) != 0
    new = z._replace(block=z.block ^ (diff & shifted[:, None] & (mode == 5)))
    return (
        s.take(o, h),
        s.take(new, h),
        s.take(o, q),
        s.take(new, q),
        (shared, local, flips, s.take(z, q), start),
    )


def timings(rng, length):
    when = np.tile(np.arange(1, T + 1), length // T)
    delay = rng.choice([0, 2, 5, 99], size=length, p=[0.35, 0.25, 0.2, 0.2])
    due = when + delay
    return np.where(due <= T, due, 0)


def record(view, z, a, y, arrival):
    return Log(view, a, y, arrival, np.where(arrival[:, None] > 0, z.change, -1))


def batch(rng, n, mode=None, audit=False):
    hist, z, o, y, meta = draw(rng, n, mode)
    a, _, bit = w.log(hist, z, rng.random(len(hist.x)), 0.1)
    log = record(hist, z, a, bit, timings(rng, len(a)))
    if not audit:
        return Device(log, o), y
    shared, local, flips, old, start = meta
    assert not (o.x[:, :, None] == o.targets[:, None, :]).any()
    assert not (hist.x[:, :, None] == hist.targets[:, None, :]).any()
    assert np.array_equal(r.slot(hist), np.repeat(r.slot(o), T))
    assert np.array_equal(log.reading, w.probe(hist, z, log.action))
    assert (log.confirmed[log.arrived == 0] == -1).all()
    assert np.array_equal(z.change[log.arrived != 0], log.confirmed[log.arrived != 0])
    assert np.array_equal(
        (np.diff(flips, axis=2, prepend=0) != 0), shared[:, None] ^ local
    )
    if mode in (4, 5):
        assert start.min() >= 3 and start.max() <= 6
    delta = w.fire(o, y) != w.fire(o, old)
    if mode != 5:
        assert not delta.any()
    else:
        assert np.array_equal(
            delta,
            (
                (((o.targets ^ w.align(o)) & 4) != 0)
                & np.take_along_axis(y.change, d.h.family(o), axis=1)
            ).astype(bool),
        )
    return [
        int(x.sum())
        for x in (
            shared,
            local,
            shared[:, None] & local,
            flips[:, :, -1],
            log.arrived != 0,
            log.action,
            delta,
        )
    ]


def trial(seed):
    rng = np.random.default_rng(seed)
    return [batch(rng, 128, i, True) for i in range(len(TEST))]


def study(seeds=SEEDS):
    return [trial(n) for n in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
