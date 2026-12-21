"""R6783. Four distinct jobs in each of two fresh transfer panels."""

import numpy as np
import rtm_repair_mixtrust_data as prior

old = prior.old
io, PINS = prior.io, prior.PINS
REG = "96389ce2e682d33fe15bea034be27767a7507dc9"
READERS = ("half", "carry", "reset", "fixed")
ORDERS = ("GGGG", "LLLL", "GLGL", "LGLG")
SEEDS = np.arange(678301, 678325).reshape(2, 4, 3)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-handoff-{label}.json"


DEST = file(6783, "data")


def job(panel, seeds):
    w = old.world.generate(int(seeds[0]))
    w.update(old.schedule(int(seeds[1])))
    if panel:
        rng = np.random.default_rng(int(seeds[2]))
        maps = old.prev.sets()[0]
        if len(maps) != 20:
            raise ValueError("Unexpected permutations")
        perm = maps[rng.integers(20, size=(6, 12))]
        w["newInput"] = 2 * rng.integers(2, size=(6, 12)) + 1 - w["second"] % 2
        for i, j in np.ndindex(6, 12):
            a, b, _, d = w["events"][i, j]
            w["route"][1, i, j, a:d] = perm[i, j]
            w["route"][4, i, j, b:d, w["second"][i, j]] = w["newInput"][i, j]
    book = old.receipt.vocabulary()
    seen, raw = old.receipt.previous(w, book)
    np.testing.assert_array_equal(seen, w["source"])
    return {**w, "book": book, "seen": seen, "pastRaw": raw}


def stack(items):
    return {k: np.stack([x[k] for x in items]) for k in items[0]}


def unpack(a, j):
    return {k: x[j] for k, x in a.items()}


def report():
    bank = stack(
        [stack([job(i, seeds) for seeds in row]) for i, row in enumerate(SEEDS)]
    )
    if len({job.tobytes() for panel in bank["seen"] for job in panel}) != 8:
        raise ValueError("Reused history")
    return {
        "run": 6783,
        "registration": REG,
        "sources": [PINS[n] for n in (6760, 6767, 6772)],
        "seeds": SEEDS.tolist(),
        "orders": ORDERS,
        "layout": "Panel then new job. R6767 fields. Scenario 1 is G and 4 is L. Each triple sets source, schedule, and stress settings (reserved in regular panel). Orders are paired on the same histories.",
    }, bank


if __name__ == "__main__":
    io.save(DEST, *report())
