"""R6516. Share prior training samples and draw fresh paired evaluation histories."""

import numpy as np
import rtm_repair_equivariant_data as data
import rtm_repair_ordered_sample as old

io = data.io
PINS = data.PINS
source = old.source
SEEDS = old.SEEDS
TEST = 651603
DEST = data.file(6516, "sample")


def report():
    prev = io.load(
        data.io.ROOT / "rtm-autoresearch-6466-prefix-repair-routing-sample.json",
        PINS[6466],
    )
    v = io.load(source.previous.score.channel.DEST, PINS[6412])
    dist = io.load(source.DEST, PINS[6441])
    rng = np.random.default_rng(TEST)
    pairs = np.stack([old.draw(rng, m, v["reverse"], 512) for m in dist["mass"]])
    if np.array_equal(pairs, prev["eval"]):
        raise ValueError("Reused sample")
    return {
        "run": 6516,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6412, 6441, 6466)],
        "test": TEST,
        "seeds": SEEDS,
        "layout": "R6448 training exactly. New draws per group, 512 independent pairs with four sign variants per pair. Same sample for both models and all readers.",
    }, {**prev, "eval": pairs}


if __name__ == "__main__":
    io.save(DEST, *report())
