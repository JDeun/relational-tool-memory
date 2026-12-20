"""R6262. Accumulate operational receipts for two disagreeing predictions."""

import numpy as np
import rtm_repair_notice_data as notice
from rtm_prefix_locks import PINS

REG = "911cc7f0dfa85bf33151557b2f6ed265785a6d5e"
io = notice.io
SEED = 626201
TRAIN = (0, 3, 6)
HOLD = (1, 2, 4, 5)


def file(n, name):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-credit-{name}.json"


DEST = file(6262, "data")


def counts(forecasts, receipts):
    delta = receipts[..., 1] != receipts[..., 2]
    if (
        not (delta.sum(-1) == 1).all()
        or not (forecasts[..., 0] != forecasts[..., 1]).all()
    ):
        raise ValueError("No unique credit")
    return (forecasts[..., 0] == delta.argmax(-1)).sum(-1)


def report():
    a = io.load(notice.DEST, PINS[6254])
    rng = np.random.default_rng(SEED)
    predictions = np.empty((6, 7, 6, 2), int)
    logs = []
    for f, c in np.ndindex(6, 7):
        actual = rng.permutation(6) < c
        recent = rng.integers(2, size=6)
        predictions[f, c] = np.stack([recent, 1 - recent], -1)
        for j, k in np.ndindex(6, 2):
            old = int(rng.integers(2))
            flip = (k == recent[j]) == actual[j]
            x, before = notice.tools.call(f, k, old, "past")
            _, after = notice.tools.call(f, k, old ^ int(flip), "past")
            logs.append([x, before, after])
    receipts = np.array(logs).reshape(6, 7, 6, 2, 3)
    history = counts(predictions, receipts)
    np.testing.assert_array_equal(history, np.tile(np.arange(7), (6, 1)))
    return {
        "run": 6262,
        "registration": REG,
        "sources": [PINS[6254]],
        "seed": SEED,
        "calls": 2 * len(logs),
        "layout": "Family, observed count condition, historical case. Predictions end in episode and relation guesses. Receipts append operation and input/before/after. Training and test are disjoint count values and tool sets.",
    }, {
        "predictions": predictions,
        "receipts": receipts,
        "counts": history,
        "family": a["family"],
        "train": np.array(TRAIN),
        "hold": np.array(HOLD),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
