"""Synchronous cohorts with delayed single requests and an unseen inhibitory mechanism."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_dewprion as base

a, m, g, c = base.a, base.m, base.g, base.c
SEEDS = range(74901001, 74901009)
TRAIN = np.array([(0, 0), (0, 0.1), (0.1, 0), (0.07, 0.03)])
TEST = np.array([(0, 0), (0, 0.14), (0.16, 0), (0.1, 0.06)] + [(0.07, 0.03)] * 6)


class World(NamedTuple):
    mech: np.ndarray
    sign: np.ndarray
    source: np.ndarray
    branch: np.ndarray
    sensor: np.ndarray
    force: np.ndarray
    action: np.ndarray
    due: np.ndarray
    task: np.ndarray
    side: np.ndarray
    start: np.ndarray
    slot: np.ndarray


def draw(rng, n, mode=None):
    shape = (n, 9, 4)
    rate = (
        TRAIN[rng.integers(4, size=n)] if mode is None else np.tile(TEST[mode], (n, 1))
    )
    joint = rng.random((n, 9, 1)) < rate[:, 0, None, None]
    local = rng.random(shape) < rate[:, 1, None, None]
    initial = c.signs(rng, (n, 1, 1)) * np.where(rng.random((n, 1, 4)) < 0.08, -1, 1)
    sign = initial * np.cumprod(np.where(joint ^ local, -1, 1), axis=1)
    prior = rng.integers(1, 4, size=(n, 1, 1))
    alt = (prior - 1 + rng.integers(1, 3, size=(n, 1, 1))) % 3 + 1
    start = rng.integers(4, 7, n)
    slot = rng.integers(4, size=n)
    diff = np.arange(1, 10)[None, :, None] - start[:, None, None]
    mask = np.zeros(shape, bool)
    if mode in (5, 9):
        mask |= diff >= 0
    if mode == 6:
        mask |= diff == 0
    if mode == 7:
        mask |= (diff >= 0) & (np.arange(4) == slot[:, None, None])
    if mode == 8:
        mask[:] = True
    mech = np.where(mask, 4 if mode in (8, 9) else alt, prior)
    branch = np.where(rng.random(shape) < 1 / 6, -1, 1)
    sensor = np.where(rng.random(shape) < (0.28 if mode == 4 else 0.08), -1, 1)
    op = rng.choice(4, size=(n, 8, 4), p=[0.5, 0.2, 0.2, 0.1])
    delay = rng.choice([0, 1, 3, 99], size=op.shape, p=[0.4, 0.25, 0.2, 0.15])
    force_delay = rng.choice([0, 1, 99], size=op.shape, p=[0.8, 0.15, 0.05])
    due = (
        np.stack((delay, force_delay), -1)
        + np.arange(1, 9)[None, :, None, None]
        + 2 * (mode == 4)
    )
    return World(
        mech,
        sign,
        c.signs(rng, shape),
        branch,
        sensor,
        c.signs(rng, op.shape),
        op,
        due,
        rng.integers(3, size=(n, 4)),
        rng.integers(2, size=(n, 4)),
        start,
        slot,
    )


def execute(mech, sign, source, branch, op, force=None):
    y = c.execute(mech, source, sign * branch, op, force)
    special = (mech == 4) & (op == 1) & (branch < 0)
    y[..., 1] = np.where(special, -sign * y[..., 0], y[..., 1])
    return y


def record(w, op=None, cut=8):
    if op is None:
        op = w.action
    when = np.arange(1, 9)[None, :, None]
    due = np.where(op == 0, w.due[..., 0], np.where(op == 3, when, w.due[..., 1]))
    arrived = np.where(due <= cut, due, 0)
    raw = execute(*(v[:, :8] for v in w[:4]), op, w.force)
    left = np.where(op == 0, raw[..., 0], np.where(op == 3, 0, w.force))
    right = np.where(
        op == 0,
        raw[..., 1],
        np.where(op == 1, raw[..., 1], raw[..., 0]) * w.sensor[:, :8],
    )
    return c.Record(
        np.where(when <= cut, op, -1),
        arrived,
        np.where(arrived > 0, left, 0),
        np.where(arrived > 0, right, 0),
    )


def query(w):
    y = execute(*(v[:, 8] for v in w[:4]), w.task)
    obs = np.take_along_axis(y, w.side[..., None], axis=2)[:, :, 0] * w.sensor[:, 8]
    return c.Facts(y, w.side, obs)


def audit(w, i):
    log = record(w)
    assert (
        not log.right[log.arrived == 0].any() and not log.left[log.arrived == 0].any()
    )
    mask = log.arrived > 0
    assert np.all(np.abs(log.right[mask]) == 1)
    k, s, u, r = w[:4]
    base = execute(k, s, u, r, 0)
    eq = (log.action == 0) & mask
    assert np.array_equal((log.left * log.right)[eq], (r * s)[:, :8][eq])
    for j in (1, 2):
        hit = (log.action == j) & mask
        other = base[:, :8, :, 2 - j]
        expected = np.where(k[:, :8] == j, (s * r)[:, :8] * w.force, other)
        if j == 1:
            expected = np.where(
                (k[:, :8] == 4) & (r[:, :8] < 0), -s[:, :8] * w.force, expected
            )
        assert np.array_equal(log.left[hit], w.force[hit])
        assert np.array_equal(log.right[hit], (expected * w.sensor[:, :8])[hit])
    natural = base[:, 8]
    new = query(w).result
    opposite = (w.task > 0) & (
        (k[:, 8] == w.task) | ((k[:, 8] == 4) & (w.task == 1) & (r[:, 8] < 0))
    )
    assert np.array_equal((natural != new).all(-1), opposite)
    assert np.array_equal(execute(k, s, u, r, 0), base)
    diff = k != k[:, :1]
    size = np.where(
        i in (5, 9),
        4 * (10 - w.start),
        np.where(i == 6, 4, np.where(i == 7, 10 - w.start, 0)),
    )
    assert np.array_equal(diff.sum((1, 2)), size)
    if i == 7:
        assert np.all(diff[np.arange(len(k)), 8, w.slot])
    assert np.all((k[:, 8] == 4) == (i in (8, 9)))
    return [
        int(x.sum())
        for x in (
            diff,
            diff[:, 8],
            k[:, 8] == 4,
            mask,
            eq,
            mask & np.isin(log.action, (1, 2)),
            opposite,
        )
    ]


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        out.append([audit(draw(rng, 128, i), i) for i in range(10)])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
