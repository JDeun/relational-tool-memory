"""A reference circuit and deployment records from history-dependent allocations."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_palecrow as d
import rtm_repair_memodaydory_tawnyprion as h

c = d.c
SEEDS = range(85301001, 85301009)
BASE = np.array(
    [
        [[0.91, 0.22], [0.37, 0.89], [0.56, 0.42]],
        [[0.51, 0.16], [0.19, 0.46], [0.29, 0.25]],
    ]
)
DUE = np.array([1.0, 0.83, 0.61])
TRUTH = (0, 1, 2, 0, 1, 2, -1, -1)


class Episode(NamedTuple):
    dev: c.Device
    wait: np.ndarray


class Event(NamedTuple):
    hist: tuple
    i: np.ndarray
    y: np.ndarray
    j: np.ndarray
    z: np.ndarray
    due: np.ndarray


def train(rng):
    p = (1 + (rng.random((112, 2, 3, 2)) < BASE).sum(0)) / 114

    def rate(e):
        return (1 + int((rng.random(1344) < e).sum())) / 1346

    return d.model(p, 1 - 2 * rate(0.21), 1 - 2 * rate(0.15), rate(0.23), rate(0.17))


def schedule(mode):
    if mode in (0, 3):
        return BASE
    if mode in (1, 4):
        return BASE[:, :, ::-1]
    if mode in (2, 5):
        return np.full_like(BASE, 0.55)
    if mode == 6:
        return np.broadcast_to(np.array([0.76, 0.19])[:, None, None], BASE.shape)
    assert mode == 7
    x = BASE.copy()
    x[:, 2] = BASE[:, 2, ::-1]
    return x


def draw(rng, n, mode=0):
    shape = n, 4
    sign = c.drawsign(rng, (n, 1)) * c.drawsign(rng, shape, 0.41 if mode == 4 else 0.23)
    k = rng.integers(3, size=n)
    b = (rng.random(n) < (0.39 if mode in (3, 5) else 0.17)).astype(int)
    op = rng.integers(2, size=shape)
    a = c.natural(
        k[:, None], sign * c.drawsign(rng, shape, 0.21), c.drawsign(rng, shape)
    )
    t = c.clamp(
        k[:, None],
        sign * c.drawsign(rng, shape, 0.15),
        c.drawsign(rng, shape),
        op,
        c.drawsign(rng, shape),
    )
    hist = a.prod(-1), op, t.prod(-1)
    drive = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.15),
        c.drawsign(rng, shape),
        rng.random(shape),
        schedule(mode)[b, k],
        1 - 2 * b,
    )
    end = (
        c.drawsign(rng, shape),
        c.drawsign(rng, shape, 0.21),
        rng.integers(2, size=shape),
        c.drawsign(rng, shape, 0.075),
    )
    task = rng.integers(3, size=shape)
    return Episode(
        c.Device(sign, k, b, hist, drive, task, np.zeros(n), end), rng.random(n)
    )


def choices(hist):
    passive, op, past = hist
    n = len(op)
    conflict = passive != past
    i = conflict.argmax(1)
    ix = np.arange(n)
    # Check the reverse causal direction on the most inconsistent channel.
    channel = 1 - op[ix, i]
    mask = (op == channel[:, None]) & ~conflict
    mask[ix, i] = False
    j = np.where(mask.any(1), mask.argmax(1), (i + 1) % 4)
    return 2 * i + channel, 2 * j + op[ix, j]


def log(ep, random=None):
    v = ep.dev
    i, j = choices(v.history) if random is None else d.random_ids(random, len(v.kind))
    due = DUE[v.task[:, 0]]
    return Event(v.history, i, c.observe(v, i), j, c.observe(v, j, due), due)


def later(ep, event):
    i = event.i
    rate = ep.dev.drive[4][np.arange(len(i)), i % 2]
    mask = (event.y == 0) & (ep.wait < 0.30 + 0.40 * rate)
    # Only release the selected response at its late event.
    return mask, np.where(mask, c.observe(ep.dev, i, 1.0e3), 0)


def hypotheses(net):
    return [h.shift(net, r) for r in h.maps(net)]


def verify(rng, mode, net):
    ep = draw(rng, 128, mode)
    v = ep.dev
    record = log(ep)
    hist, i, y, j, z, due = record
    late, result = later(ep, record)
    assert (i // 2 != j // 2).all()
    assert np.array_equal(late, abs(result) == 1) and not (late & (y != 0)).any()
    assert np.array_equal(c.observe(v, j, due), z)
    assert np.array_equal(choices(hist), (i, j))
    s = d.posterior(net, hist)
    full = d.read(net, s, record[1:])
    np.testing.assert_allclose(full.sum(1), 1.0, rtol=0, atol=1.0e-13)
    a = c.query(v, np.zeros_like(v.task))[0]
    for q in (1, 2):
        b = c.query(v, np.full_like(v.task, q))[0]
        assert (b[:, :, q - 1] == -a[:, :, q - 1]).all()
        assert np.array_equal(
            (b != a).all(-1), np.broadcast_to(v.kind[:, None] == q - 1, v.task.shape)
        )
    return [int(t.sum()) for t in (abs(y), abs(z), late, (i // 2 == 0), v.fault)]


def study(seeds=SEEDS):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        net = train(rng)
        rows.append([verify(rng, i, net) for i in range(8)])
    return rows


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
