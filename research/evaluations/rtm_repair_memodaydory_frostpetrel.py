"""A four-channel device with an informative timeout and a shared relay."""

import json
from typing import NamedTuple

import numpy as np

SEEDS = range(81501001, 81501009)
RATES = np.array(
    [
        [[0.96, 0.28], [0.32, 0.93], [0.43, 0.50]],
        [[0.44, 0.12], [0.15, 0.48], [0.20, 0.24]],
    ]
)
DUE = np.array([1.0, 0.78, 0.56])
MODES = ("normal", "often", "clean", "reversed", "flat", "slow_only", "weak", "common")
Y = np.array([-1, 0, 1])
CANCEL = 2


class Device(NamedTuple):
    sign: np.ndarray
    kind: np.ndarray
    fault: np.ndarray
    history: tuple
    drive: tuple
    task: np.ndarray
    change: np.ndarray
    final: tuple


def drawsign(rng, n, p=0.5):
    return np.where(rng.random(n) < p, -1, 1)


def natural(kind, x, r):
    return np.stack(
        (np.where(kind == 1, r * x, r), np.where(kind == 1, r, r * x)), axis=-1
    )


def clamp(kind, x, r, op, force):
    a, b = np.moveaxis(natural(kind, x, r), -1, 0)
    return np.stack(
        [
            np.where(op == 0, force, np.where(kind == 1, x * force, a)),
            np.where(op == 1, force, np.where(kind == 0, x * force, b)),
        ],
        -1,
    )


def draw(rng, n, mode=0):
    shape = (n, 4)
    s = drawsign(rng, (n, 1)) * drawsign(rng, shape, 0.44 if mode == 6 else 0.19)
    k = rng.choice(3, size=n, p=[0.15, 0.15, 0.70] if mode == 7 else None)
    fault = (
        rng.random(n) < (0.48 if mode == 1 else 0.0 if mode == 2 else 0.22)
    ).astype(int)
    op = rng.integers(2, size=shape)
    force = drawsign(rng, shape)
    passive = natural(k[:, None], s * drawsign(rng, shape, 0.24), drawsign(rng, shape))
    old = clamp(
        k[:, None], s * drawsign(rng, shape, 0.18), drawsign(rng, shape), op, force
    )
    hist = (passive.prod(-1), op, old.prod(-1))
    rates = RATES[fault, k]
    if mode == 3:
        rates = rates[:, ::-1]
    if mode == 4:
        rates = np.full_like(rates, 0.62)
    polarity = np.ones(n, int) if mode == 5 else 1 - 2 * fault
    drive = (
        drawsign(rng, shape),
        drawsign(rng, shape, 0.18),
        drawsign(rng, shape),
        rng.random(shape),
        rates,
        polarity,
    )
    end = (
        drawsign(rng, shape),
        drawsign(rng, shape, 0.24),
        rng.integers(2, size=shape),
        drawsign(rng, shape, 0.08),
    )
    return Device(
        s, k, fault, hist, drive, rng.integers(3, size=shape), rng.random(n), end
    )


def observe(dev, i, limit=1.0):
    ix = np.arange(len(i))
    at = ix, i // 2
    op = i % 2
    root, noise, force, due, rate, polarity = dev.drive
    raw = clamp(dev.kind, dev.sign[at] * noise[at], root[at], op, force[at])
    y = raw.prod(-1) * polarity
    return np.where(due[at] < rate[ix, op] * limit, y, 0)


def command(dev, p):
    changed = dev.change < p
    return (dev.task + changed[:, None]) % 3, changed


def query(dev, task):
    root, err, side, noise = dev.final
    pair = natural(dev.kind[:, None], dev.sign * err, root)
    a, b = pair[:, :, 0], pair[:, :, 1]
    force = np.where(task == 1, -a, -b)
    test = clamp(dev.kind[:, None], dev.sign * err, root, task - 1, force)
    actual = np.where((task == 0)[:, :, None], pair, test)
    reading = np.take_along_axis(actual, side[:, :, None], 2)[:, :, 0] * noise
    return actual, side, reading


def infer(prior, side, reading):
    s = np.where(prior >= 0, 1, -1)
    return np.stack(
        (np.where(side == 0, 1, s) * reading, np.where(side == 1, 1, s) * reading), -1
    )


def take(v, q):
    return np.take_along_axis(v.reshape(-1, 4, 3), q[:, :, None], 2)[:, :, 0]


def grade(dev, q, scores, ref):
    truth, side, reading = query(dev, q)
    pred = {k: infer(take(v, q), side, reading) == truth for k, v in scores.items()}
    base = pred[ref].all(-1)

    def audit(ok):
        both = ok.all(-1)
        return [
            int(x.sum())
            for x in (
                ok[:, :, 0],
                ok[:, :, 1],
                both,
                both & ~base,
                base & ~both,
                *(both & (q == t) for t in range(3)),
            )
        ]

    return {k: audit(v) for k, v in pred.items()}


def check(dev, p):
    task, changed = command(dev, p)
    n = len(task)
    i = 2 * (np.arange(n) % 4) + dev.task[:, 0] % 2
    y = observe(dev, i)
    j = 2 * ((i // 2 + 2 + (y > 0)) % 4) + (y < 0)
    z = observe(dev, j, DUE[task[:, 0]])
    assert (i // 2 != j // 2).all() and np.isin(y, Y).all() and np.isin(z, Y).all()
    assert CANCEL not in Y and np.array_equal((task != dev.task).all(1), changed)
    assert np.array_equal(z, np.where(z != 0, observe(dev, j), 0))
    before = query(dev, 0 * task)[0]
    for cmd in (1, 2):
        after = query(dev, 0 * task + cmd)[0]
        assert (after[:, :, cmd - 1] == -before[:, :, cmd - 1]).all()
        assert np.array_equal(
            (before != after).all(2),
            np.broadcast_to(dev.kind[:, None] == cmd - 1, task.shape),
        )
    assert np.array_equal(before, query(dev, 0 * task)[0])
    return [
        int(t.sum()) for t in (dev.fault, abs(y), abs(z), (y == 0) & (z == 0), changed)
    ]


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        out.append([check(draw(rng, 128, i), 0.6) for i in range(len(MODES))])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
