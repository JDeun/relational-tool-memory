"""R6448. Sample paired observations without revealing their hidden direction."""

import numpy as np
import rtm_repair_ordered_data as data
import rtm_repair_source_mass as source

PINS = data.PINS
io = data.io
DEST = data.file(6448, "sample")
SEEDS = (644801, 644802)
TEST = 644803


def draw(rng, mass, reverse, n):
    if not np.allclose(mass[reverse], mass, rtol=0, atol=1e-15):
        raise ValueError("Asymmetric marginal")
    ids = rng.choice(len(mass), size=(n, 2), p=mass / mass.sum())
    change = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], bool)
    return np.where(change, reverse[ids[:, None]], ids[:, None])


def training(seed, labels, mass, v):
    rng = np.random.default_rng(seed)
    ids = draw(rng, mass, v["reverse"], 1024).reshape(-1, 2)
    rows = rng.integers(len(labels), size=1024).repeat(4)
    topic = labels[rows]
    strength = v["part"][ids].sum(-1)
    target = (1 + np.where(topic == 0, strength[:, 0], -strength[:, 1])) / 2
    np.testing.assert_allclose(target.reshape(-1, 4).mean(-1), 0.5, atol=1e-13, rtol=0)
    return rows, ids, target


def report():
    old = io.load(data.base.DEST, PINS[6394])
    previous = io.load(source.previous.score.DEST, PINS[6419])
    v = io.load(source.previous.score.channel.DEST, PINS[6412])
    dist = io.load(source.DEST, PINS[6441])
    labels = np.r_[old["train"], previous["topic"]]
    if len(labels) != 144 or not np.isin(labels, [0, 1]).all():
        raise ValueError("Unexpected training labels")
    rng = np.random.default_rng(TEST)
    ix = np.stack([draw(rng, m, v["reverse"], 512) for m in dist["mass"]])
    rows, ids, target = [
        np.stack(x)
        for x in zip(
            *(training(seed, labels, dist["mass"][0], v) for seed in SEEDS), strict=True
        )
    ]
    return {
        "run": 6448,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6394, 6412, 6419, 6441)],
        "seeds": SEEDS,
        "test": TEST,
        "layout": "Training rows from 96 development and 48 prior priority tickets. Evaluation indices by population group, independent draw, sign variant and source. No held ticket key or evaluation conditional labels.",
    }, {"labels": labels, "row": rows, "ids": ids, "target": target, "eval": ix}


if __name__ == "__main__":
    io.save(DEST, *report())
