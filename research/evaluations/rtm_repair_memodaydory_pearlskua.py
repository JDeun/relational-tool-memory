"""Two potentially asynchronous changes, four positions, and a deadline."""

import json
from itertools import product
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_hazelpipit as d

h, m, a, c = d.h, d.m, d.a, d.c
SEEDS = range(79301001, 79301009)
TIMES = tuple(product((0, 4, 6), repeat=2))
NENV = 12


class Device(NamedTuple):
    w: h.World
    deadline: np.ndarray


def draw(rng, n, mode=0):
    shape = (n, 9, 4)
    ss, kk = TIMES[mode] if mode < 9 else (0, 0)
    time = np.arange(1, 10)[None, :, None]
    slot = rng.integers(4, size=n)
    area = slot[:, None, None] == np.arange(4)

    def noise(p, size):
        return np.where(rng.random(size) < p, -1, 1)

    first = c.signs(rng, (n, 1, 1)) * noise(0.14, (n, 1, 4))
    sign = first * np.where((ss > 0) & (time >= ss), -1, 1)
    k = rng.integers(1, 4, size=(n, 1, 1))
    replacement = (k - 1 + rng.integers(1, 3, size=(n, 1, 1))) % 3 + 1
    changed = (
        ((kk > 0) & (time >= kk))
        | ((mode == 10) & (time >= 4) & (time < 6))
        | ((mode == 11) & (time >= 4) & area)
    )
    mech = np.where(changed, replacement, k)
    sensor = noise(0.09, shape)
    if mode == 9:
        sensor[:, 5:8] *= -1
    op = rng.choice(3, size=(n, 8, 4), p=[0.5, 0.25, 0.25])
    u = rng.random((n, 8, 4, 2))
    due = np.where(u < [0.83, 0.90], time[:, :8, :, None], 99)
    w = h.World(
        mech,
        sign,
        c.signs(rng, shape),
        noise(0.16, shape),
        sensor,
        c.signs(rng, op.shape),
        op,
        due,
        rng.integers(3, size=(n, 4)),
        rng.integers(2, size=(n, 4)),
        np.full(n, ss),
        slot,
    )
    return Device(w, u[:, -1, :, 1])


def prefix(dev):
    return d.prefix(dev.w)


def execute(dev, ids, rate=0.90):
    w = dev.w
    j = ids // 2
    op = ids % 2 + 1
    ix = (np.arange(len(ids)), 7, j)
    forced = w.force[ix]
    pair = c.execute(w.mech[ix], w.source[ix], w.sign[ix] * w.branch[ix], op, forced)
    sensed = pair[np.arange(len(ids)), 2 - op] * w.sensor[ix]
    return np.where(dev.deadline[np.arange(len(ids)), j] < rate, sensed * forced, 0)


def audit(rng, n, i):
    dev = draw(rng, n, i)
    w = dev.w
    ss, kk = TIMES[i] if i < 9 else (0, 0)
    cs = w.sign != w.sign[:, :1]
    ck = w.mech != w.mech[:, :1]
    assert cs.sum() == (n * 4 * (10 - ss) if ss else 0)
    assert ck.sum() == (
        n * 4 * (10 - kk) if kk else (8 * n if i == 10 else 6 * n if i == 11 else 0)
    )
    ids = rng.integers(8, size=n)
    one = execute(dev, ids)
    two = 2 * ((ids // 2 + 1 + (one > 0)) % 4) + (one < 0)
    z = execute(dev, two)
    late = execute(dev, two, 0.65)
    assert ((ids // 2) != (two // 2)).all()
    assert np.array_equal(np.where(late == 0, 0, z), late)
    plan = d.actions(ids)
    plan[np.arange(n), -1, two // 2] = 1 + two % 2
    x = m.evidence(h.record(w, plan))
    assert np.array_equal(x[:, :7], prefix(dev))
    for j, y in ((ids, one), (two, z)):
        assert np.array_equal(x[np.arange(n), -1, j // 2].sum(1), y)
    natural = h.execute(*w[:4], 0)
    for command in (1, 2):
        v = h.execute(*w[:4], command)
        assert np.array_equal(v[..., command - 1], -natural[..., command - 1])
        assert np.array_equal((v != natural).all(3), w.mech == command)
    assert np.array_equal(h.execute(*w[:4], 0), natural)
    facts = h.query(w)
    assert np.array_equal(facts.result, h.execute(*(v[:, 8] for v in w[:4]), w.task))
    return [int(v.sum()) for v in (cs, ck, abs(x[:, :7]), abs(one), abs(z), abs(late))]


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        out.append([audit(rng, 128, i) for i in range(NENV)])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
