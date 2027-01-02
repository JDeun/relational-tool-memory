"""Reconstruct all 22 R8627 paths from logits and independent ridge scores."""

import numpy as np
from rtm_repair_memodayprofile_verify import _integers


def _floats(x, shape, dtype=np.float32):
    x = np.asarray(x)
    if x.shape != shape or x.dtype != dtype or not np.isfinite(x).all():
        raise ValueError("Invalid decision tensor")
    return x


def _difference(raw, key):
    # Both subtractions stay in FP32, including the difference of margins.
    logits = _floats(raw[key], (3, 2, 256, 8))
    margin = logits[..., 0] - logits[..., 1]
    return margin[:, 0] - margin[:, 1]


def _mismatch(raw, pred):
    order = _integers(raw["timedOrder"], (32, 8), 32)
    expected = np.random.default_rng(858404).permutation(np.arange(256) % 32)
    if not np.array_equal(order.ravel(), expected):
        raise ValueError("Changed pairing of timed prompts and orders")
    days = _integers(raw["timedPred"], (32, 4, 8), 8)
    mask = np.asarray(raw["timedMask"])
    if mask.shape != days.shape or mask.dtype != bool:
        raise ValueError("Invalid timed reread mask")
    out = np.empty((2, 4), dtype=np.int64)
    for arm, column in enumerate((0, 3, 4, 16)):
        frozen = pred[0, column, np.arange(256), expected]
        out[0, arm] = np.count_nonzero(days[:, arm].ravel() != frozen)
        out[1, arm] = np.count_nonzero(mask[:, arm] != (column == 16))
    return out


def check(raw, pairs, score):
    """Rebuild discrete outputs independently of the stored student margins."""
    pairs = _integers(pairs, (32, 2), 8)
    if (pairs[:, 0] == pairs[:, 1]).any():
        raise ValueError("The two candidate sources must have different dates")
    score = _floats(score, (3, 3, 256, 7), np.float64)
    soft = _difference(raw, "logits")
    hard = _difference(raw, "hardLogits")
    dual = _difference(raw, "pairedLogits")
    previous = _floats(raw["oldLogits"], (3, 256, 8))
    old = previous[..., 0] - previous[..., 1]
    linear = _floats(raw["linear"], (3, 256))
    positive = raw["logits"][:, 0, :, 0] - raw["logits"][:, 0, :, 1]
    written = _floats(raw["values"], (3, 256, 8, 8)).argmax(-1)
    off = _floats(raw["off"], (256, 8)).argmax(-1)[:, None]

    pred = np.empty((3, 22, 256, 32), dtype=np.int64)
    for seed, row in enumerate(pred):
        # A nonnegative score always selects the original personal commitment.
        columns = {
            0: soft[seed],
            1: old[seed],
            2: hard[seed],
            3: score[0, 0, :, seed],
            4: score[0, 0, :, 3],
            5: score[0, 0, :, 4 + seed],
            6: score[0, 1, :, seed],
            7: score[0, 2, :, seed],
            8: score[1, 0, :, seed],
            9: score[2, 0, :, seed],
            10: score[1, 0, :, 3],
            14: soft[seed],
            15: score[0, 0, :, seed],
            16: dual[seed],
            17: linear[seed],
            18: score[0, 1, :, 3],
            19: score[2, 0, :, 3],
            20: score[0, 2, :, 3],
            21: positive[seed],
        }
        for index, margin in columns.items():
            chosen = pairs.T[(margin < 0).astype(np.int64)]
            if index in (0, 1, 2, 15, 16, 21):
                chosen = written[seed, np.arange(256)[:, None], chosen]
            row[index] = chosen
        kept = soft[seed, :, None] >= 0
        row[11] = off
        row[12] = np.where(kept, off, row[0])
        row[13] = np.where(kept, row[0], off)
    return {"prediction": pred, "mismatch": _mismatch(raw, pred)}
