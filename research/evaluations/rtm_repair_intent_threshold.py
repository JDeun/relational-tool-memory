"""R6486. Evaluate training-only false-open control without refitting on test."""

import numpy as np
import rtm_repair_intent_outcome as v

p = v.p
PINS = p.PINS
io = p.io
DEST = v.score.data.file(6486, "threshold")
LOW = p.GATES.index("joint")
HIGH = p.GATES.index("conservative")


def report():
    a = io.load(p.data.DEST, PINS[6480])
    keys = io.load(v.score.DEST, PINS[6484])
    scores = io.load(p.DEST, PINS[6483])
    w = io.load(v.DEST, PINS[6485])
    y = a["train_target"]
    q = scores["oof"]
    threshold = np.maximum(0, q[:, y < 0].max(-1))
    np.testing.assert_allclose(threshold, scores["cutoff"], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        scores["scores"][:, LOW] > threshold[:, None], scores["open"][:, HIGH]
    )
    if np.any(scores["open"][:, HIGH] & ~scores["open"][:, LOW]):
        raise ArithmeticError("Non-monotone threshold")
    keep = q > threshold[:, None]
    if keep[:, y < 0].any():
        raise ArithmeticError("Training false open")
    delta = w["values"][:, HIGH, :, 0] - w["values"][:, LOW, :, 0]
    return {
        "run": 6486,
        "registration": p.data.REG,
        "freeze": v.score.FREEZE,
        "sources": [PINS[i] for i in (6480, 6483, 6484, 6485)],
        "layout": "Development positive count after tuning and test deltas versus 0. Outcome order as R6485, gate metrics as R6484.",
    }, {
        "threshold": threshold,
        "keptTrain": keep[:, y > 0].sum(-1),
        "delta": delta,
        "generalDelta": keys["general"][:, HIGH] - keys["general"][:, LOW],
        "gateDelta": keys["rate"][:, HIGH] - keys["rate"][:, LOW],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
