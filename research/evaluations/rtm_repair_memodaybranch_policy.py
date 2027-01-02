"""R8747. Lock separate policy selections and mechanism checks before joining labels."""

import numpy as np
import rtm_repair_memodaybranch_data as data


def freeze(raw, memory):
    scores = raw["scores"]
    if (
        scores.shape != (64, 7, 5, 8)
        or raw["singleScores"].shape != (8, 3, 5, 8)
        or raw["stateDelta"].shape[0] != 64
        or raw["stateDelta"].shape[-1] != 5
    ):
        raise ValueError("Unexpected branch trace")
    if (
        np.min(raw["timing"]) <= 0
        or np.min(raw["singleTiming"]) <= 0
        or np.min(raw["lengths"]) <= 0
    ):
        raise ValueError("Incomplete profile")
    idx = np.arange(0, 64, 8)
    choice = memory["choice"][idx]
    copy = scores[idx, 1 + choice]
    seq = np.stack((copy, scores[idx, 3 + choice], scores[idx, 0]), axis=1)
    state = raw["stateDelta"].max(1)
    spread = np.abs(scores[:, 1] - scores[:, 2]).max(2)
    if (spread - raw["vocabDelta"] > 1e-6).any():
        raise ValueError("Inconsistent score change")
    return {
        "pred": scores.argmax(-1),
        "state": state,
        "vocab": raw["vocabDelta"],
        "dateDelta": spread,
        "arithmetic": raw["arithmetic"],
        "singleDiff": np.abs(seq - raw["singleScores"]).max((0, 2, 3)),
        "singleMatch": (seq.argmax(-1) == raw["singleScores"].argmax(-1)).sum((0, 2)),
    }


def report():
    ep = data.read(8744)
    records = [freeze(data.read(n), ep) for n in (8745, 8746)]
    return {
        "run": 8747,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8744, 8745, 8746)],
        "arms": data.ARMS,
        "layout": "Eight-day choices fixed without clean labels. Cache deltas for A/B, off/A, off/B, damaged/rebuilt opposite, restored/rebuilt original.",
    }, {k: np.stack([r[k] for r in records]) for k in records[0]}


if __name__ == "__main__":
    data.io.save(data.file(8747, "policy"), *report())
