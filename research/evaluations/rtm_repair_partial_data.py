"""R6760. Generate two overlapping local changes with staggered recoveries."""

import numpy as np
import rtm_repair_fanout_data as prev

io, PINS = prev.io, prev.PINS
REG = "22162d261c4573798d49a978db162dcbd8498e17"
receipt = prev.prev.receipt
world = prev.prev.world
SEEDS = (676001, 676002)
SCENARIOS = ("stable", "globalSwap", "allUnrelated", "oneUnrelated", "overlap")
READERS = (
    "partial",
    "whole",
    "factorized",
    "oldIndependent",
    "uniform257",
    "structured257",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-partial-{label}.json"


DEST = file(6760, "data")


def schedule(seed):
    shape = (world.F, world.P)
    rng = np.random.default_rng(seed)
    events = np.array([16, 35, 54, 73]) + rng.integers(4, size=(*shape, 4))
    first = rng.integers(4, size=shape)
    second = 2 * (1 - first // 2) + rng.integers(2, size=shape)
    new = (second + rng.integers(1, 4, size=shape)) % 4
    t = np.arange(world.T)
    a, b, c, d = [u[..., None] for u in np.moveaxis(events, -1, 0)]
    now = (t >= a) & (t < d)
    col = np.arange(4)
    routing = np.broadcast_to(col, (len(SCENARIOS), *shape, world.T, 4)).astype(np.int8)
    routing[1, now] = [2, 3, 0, 1]
    routing[2, now] = 4
    local = ((t >= a) & (t < c))[..., None] & (first[..., None, None] == col)
    extra = ((t >= b) & (t < d))[..., None] & (second[..., None, None] == col)
    routing[3, local] = 4
    routing[4] = np.where(extra, new[..., None, None], routing[3])
    return {
        "route": routing,
        "events": events,
        "first": first,
        "second": second,
        "newInput": new,
        "onset": events[..., 0],
        "end": events[..., 3],
    }


def report():
    w = world.generate(SEEDS[0])
    w.update(schedule(SEEDS[1]))
    book = receipt.vocabulary()
    seen, raw = receipt.previous(w, book)
    np.testing.assert_array_equal(seen, w["source"])
    return {
        "run": 6760,
        "registration": REG,
        "sources": [PINS[6721], PINS[6729]],
        "seeds": SEEDS,
        "families": receipt.tools.FAMILIES,
        "scenarios": SCENARIOS,
        "layout": "Six library families, twelve independent sequences each, 96 requests. One unrelated output and a second remapping on the other service, with separate onsets and returns. Histories re-read from live library receipts. The generator alone knows the latent routes.",
    }, {**w, "book": book, "seen": seen, "pastRaw": raw}


if __name__ == "__main__":
    io.save(DEST, *report())
