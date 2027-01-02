"""R6729. Two new panels, including out-of-family connections."""

from itertools import product

import numpy as np
import rtm_repair_switchboard_data as prev

io, PINS = prev.io, prev.PINS
REG = "735d642f9a79c7eae3e52e193e0bf46a4f862c2e"
SEEDS = (672901, 672902, 672903)
MAPS = np.array(list(product(range(4), repeat=4)), dtype=np.int8)
IDENTITY = np.arange(4)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-fanout-{label}.json"


DEST = file(6729, "data")


def sets():
    unique = np.array([len(set(m)) for m in MAPS])
    preserves = (MAPS % 2 == IDENTITY % 2).all(-1)
    single = (MAPS != IDENTITY).sum(-1) == 1
    pools = [
        MAPS[(unique == 4) & ~preserves],
        MAPS[single],
        MAPS[(unique == 2) & ~preserves],
        MAPS[unique == 1],
    ]
    if [len(p) for p in pools] != [20, 12, 80, 4]:
        raise ValueError("Unexpected route families")
    return pools


def panel(index, seed):
    w = prev.world.generate(seed)
    if index:
        rng = np.random.default_rng(SEEDS[2])
        t = np.arange(96)
        inside = (t >= w["onset"][..., None]) & (t < w["end"][..., None])
        for i, pool in enumerate(sets(), 1):
            m = pool[rng.integers(len(pool), size=(6, 12))]
            w["route"][i] = np.where(inside[..., None], m[..., None, :], IDENTITY)
    book = prev.receipt.vocabulary()
    seen, raw = prev.receipt.previous(w, book)
    np.testing.assert_array_equal(seen, w["source"])
    return {**w, "book": book, "seen": seen, "pastRaw": raw}


def report():
    panels = [panel(i, seed) for i, seed in enumerate(SEEDS[:2])]
    return {
        "run": 6729,
        "registration": REG,
        "sources": [PINS[6721]],
        "seeds": SEEDS,
        "families": prev.receipt.tools.FAMILIES,
        "scenarios": [
            prev.world.NAMES,
            ("stable", "crossPermutation", "singleDuplicate", "twoCross", "broadcast"),
        ],
        "layout": "Two fresh panels in R6721 format. Fixed seed 672903 for uniform choices from pools of 20,12,80,4 maps by library and path in panel two. All historical bits from separate public calls.",
    }, {k: np.stack([p[k] for p in panels]) for k in panels[0]}


def unpack(data, j):
    return {k: x[j] for k, x in data.items()}


if __name__ == "__main__":
    io.save(DEST, *report())
