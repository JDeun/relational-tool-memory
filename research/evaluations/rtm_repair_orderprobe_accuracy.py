"""R6659. Independent instruction transfer, paired by language and template."""

import numpy as np
import rtm_repair_orderprobe_gate as gate
import rtm_repair_span_accuracy as prior

data = gate.data
io = gate.io
PINS = gate.PINS
DEST = data.file(6659, "accuracy")
FREEZE = "479d1b03b0d3637383e5ea9057653d9c299d65b5"
SEED = 665901


def grade(scores, mask, base):
    if (
        scores.shape != (2, 3, 68)
        or mask.shape != (2, 3, 96)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid predictions")
    actual = scores[:, :, 36:].reshape(2, 3, 2, 8, 2) > 0
    right = actual == np.array([True, False])
    count = right.sum(-2)
    rates = right.mean((2, 3, 4))
    both = right.all(-1).sum((2, 3))
    old = mask == np.repeat([True, False], 48)
    transfer = old.mean(-1)
    pairs = old.reshape(2, 3, 2, 48).all(2).sum(-1)
    gain = rates[:, 0] - rates[:, 2]
    change = transfer[:, 0] - base
    passed = np.column_stack(
        [
            (count[:, 0] >= 7).all((1, 2)),
            gain >= 0.05 - 1.0e-12,
            change >= 0.05 - 1.0e-12,
        ]
    )
    w = np.random.default_rng(SEED).integers(8, size=(10000, 2, 8))
    series = right.mean(-1)
    sample = sum(np.take(series[:, :, l], w[:, l], axis=2).mean(-1) for l in (0, 1)) / 2
    points = np.stack((sample[:, 0], sample[:, 0] - sample[:, 2]), 1)
    return {
        "correct": right,
        "counts": count,
        "rate": rates,
        "both": both,
        "old": transfer,
        "pairs": pairs,
        "gain": gain,
        "change": change,
        "passed": passed,
        "interval": np.quantile(points, [0.025, 0.975], axis=-1),
    }


def report():
    u = io.load(gate.DEST, PINS[6658])
    base = io.load(prior.DEST, PINS[6623])["overall"][:, 0, 2]
    return {
        "run": 6659,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6623], PINS[6658]],
        "seed": SEED,
        "methods": gate.HEADS,
        "layout": "Fresh text by model, method, language, pair, intent. Count out of eight per language and intent. Rates over 32. Old evaluates the combined task filter and order judgment on 96 rows. Intervals for centered accuracy and gain over trigrams.",
    }, grade(u["score"], u["mask"], base)


if __name__ == "__main__":
    io.save(DEST, *report())
