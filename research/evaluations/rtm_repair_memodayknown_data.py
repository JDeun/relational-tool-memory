"""R9502. Shared target cache with a matched or misleading reference channel."""

import numpy as np
import rtm_repair_memodayknown_theory as m
import rtm_repair_memodayscalelog_data as source
from rtm_repair_memodaytwincache_data import generate


def report():
    seed = 950201
    # Split the reference stream from the address history stream.
    base = generate(source.read(9329)["route"], seed)
    cache = base.pop("cache")
    target = cache[:, 1, :, 0]
    gen = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    draw = gen.integers(64, size=(512, 2, 8), dtype=np.int16)
    thresholds = np.array([[24, 2], [13, 13], [2, 24]])
    reference = np.where(draw[:, None] < thresholds[:, :, None], -1, 1).astype(np.int8)
    return {
        "run": 9502,
        "registration": m.REG,
        "sources": [m.PINS[9329]],
        "seed": seed,
        "scenarios": m.SCENARIOS,
        "layout": "Target first copy shared. Positive immutable reference truth. The same uniform integers per history and twin control three reference error rates in units of 1/64.",
    }, dict(base, target=target, reference=reference, draw=draw)


if __name__ == "__main__":
    m.io.save(m.file(9502, "data"), *report())
