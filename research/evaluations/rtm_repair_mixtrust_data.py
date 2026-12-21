"""R6767. Fresh trajectories with regular and cross-coordinate changes."""

import numpy as np
import rtm_repair_mixtrust_tune as src

old = src.old
io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6767, "data")
FREEZE = "9d50f5e3bb2296556cf73e6aec6312c9085f1166"
PIN = "68333c6f0ad39e607a8651478f5c7858e0b3e2433dcb5b70a8db3144af31ac8c"
SEEDS = tuple(range(676601, 676606))


def panel(stress):
    start = 2 * int(stress)
    w = old.world.generate(SEEDS[start])
    w.update(old.schedule(SEEDS[start + 1]))
    if stress:
        rng = np.random.default_rng(SEEDS[-1])
        maps = old.prev.sets()[0]
        if len(maps) != 20:
            raise ValueError("Unexpected permutation pool")
        permutation = maps[rng.integers(len(maps), size=(6, 12))]
        w["newInput"] = 2 * rng.integers(2, size=(6, 12)) + 1 - w["second"] % 2
        for i, j in np.ndindex(6, 12):
            a, b, _, d = w["events"][i, j]
            w["route"][1, i, j, a:d] = permutation[i, j]
            w["route"][4, i, j, b:d, w["second"][i, j]] = w["newInput"][i, j]
    book = old.receipt.vocabulary()
    seen, raw = old.receipt.previous(w, book)
    np.testing.assert_array_equal(w["source"], seen)
    return {**w, "book": book, "seen": seen, "pastRaw": raw}


def report():
    if PIN != PINS[6766]:
        raise ValueError("Freeze tuning before new inputs")
    rows = [panel(stress) for stress in (False, True)]
    return {
        "run": 6767,
        "registration": REG,
        "sources": [PINS[i] for i in (6760, 6766)],
        "commit": FREEZE,
        "freeze": PIN,
        "seeds": SEEDS,
        "layout": "Two new R6760 panels. The second uses cross-type permutations at index 1 and cross-type remapping for the second change at index 4. No new reader choices from these draws.",
    }, {k: np.stack([x[k] for x in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
