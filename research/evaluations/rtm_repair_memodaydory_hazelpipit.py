"""Maintenance is public, its effects on signs, mechanisms and sensors are hidden."""

import json

import numpy as np
import rtm_repair_memodaydory_mossheron as h

a, m, c = h.a, h.m, h.c
SEEDS = range(77301001, 77301009)
MODES = (
    "steady",
    "sign",
    "cause",
    "both",
    "brief",
    "local",
    "slot",
    "split",
    "novel",
    "meter",
)


def draw(rng, n, mode="steady"):
    assert mode in MODES
    shape = (n, 9, 4)
    t = np.arange(9)[None, :, None]
    slot = rng.integers(4, size=n)
    here = slot[:, None, None] == np.arange(4)

    def bit(p, size):
        return 1 - 2 * (rng.random(size) < p)

    v = c.signs(rng, (n, 1, 1)) * bit(0.11, (n, 1, 4))
    change = bit(0.025, (n, 9, 1)) * bit(0.015, shape)
    change[:, 0] = 1
    clean = v * np.cumprod(change, axis=1)
    sflip = (t >= 4) & ((mode in ("sign", "both", "split")) | ((mode == "slot") & here))
    sign = clean * np.where(sflip, -1, 1)
    prior = rng.integers(1, 4, size=(n, 1, 1))
    alt = (prior - 1 + rng.integers(1, 3, size=(n, 1, 1))) % 3 + 1
    mask = (
        (t >= 4)
        & ((mode in ("cause", "both", "novel")) | ((mode in ("local", "split")) & here))
    ) | ((t == 4) & (mode == "brief"))
    mech = np.where(mask, 4 if mode == "novel" else alt, prior)
    sensor = bit(0.07, shape)
    if mode == "meter":
        sensor[:, 4:8] *= -1
    actions = rng.choice(3, size=(n, 8, 4), p=[0.5, 0.25, 0.25])
    due = np.where(
        rng.random((n, 8, 4, 2)) < [0.88, 0.9], np.arange(1, 9)[None, :, None, None], 99
    )
    w = h.World(
        mech,
        sign,
        c.signs(rng, shape),
        bit(0.12, shape),
        sensor,
        c.signs(rng, actions.shape),
        actions,
        due,
        rng.integers(3, size=(n, 4)),
        rng.integers(2, size=(n, 4)),
        np.full(n, 5),
        slot,
    )
    assert np.array_equal((mech != prior), mask)
    assert np.array_equal(sign != clean, sflip)
    return w


def actions(ids):
    op = h.base.schedule(len(ids), "cycle").copy()
    op[:, -1] = 3
    op[np.arange(len(ids)), -1, ids // 2] = 1 + ids % 2
    return op


def prefix(w):
    op = h.base.schedule(len(w.task), "cycle")
    return m.evidence(h.record(w, op, 7))[:, :7]


def history(w, ids):
    return m.evidence(h.record(w, actions(ids)))


def train(rng):
    w = draw(rng, 512)
    return a.fit(m.evidence(h.record(w)))


def audit(rng, mode, n):
    w = draw(rng, n, mode)
    ids = rng.integers(8, size=n)
    op = actions(ids)
    log = h.record(w, op)
    x = m.evidence(log)
    assert np.array_equal(prefix(w), x[:, :7])
    assert not x[log.arrived == 0].any()
    assert (np.abs(x[:, -1]).sum((1, 2)) <= 1).all()
    mech, s, _, branch = w[:4]
    raw = h.execute(*w[:4], 0)
    f = h.execute(*(v[:, :8] for v in w[:4]), op, w.force)
    assert np.array_equal(h.execute(*w[:4], 0), raw)
    for j in (1, 2):
        active = op == j
        assert np.array_equal(f[..., j - 1][active], w.force[active])
        new = h.execute(*w[:4], j)
        reacts = (mech == j) | ((mech == 4) & (branch < 0) & (j == 1))
        assert np.array_equal(new[..., j - 1], -raw[..., j - 1])
        assert np.array_equal(new[..., 2 - j] != raw[..., 2 - j], reacts)
    assert np.array_equal(raw.prod(-1), s * branch)
    assert np.array_equal(
        h.query(w).result, h.execute(*(v[:, 8] for v in w[:4]), w.task)
    )
    return [
        int(y.sum())
        for y in (
            (mech != mech[:, :1]),
            (mech[:, 8] != mech[:, 0]),
            abs(x),
            abs(x[:, -1]),
            (op != 3),
        )
    ]


def study(seeds=SEEDS):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        out.append([audit(rng, k, 128) for k in MODES])
    return out


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
