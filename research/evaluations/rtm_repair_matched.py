"""R6088. Post-hoc replay at identical probe locations and message novelty."""

import numpy as np
import rtm_repair_score as score

data = score.data
PINS = score.PINS
io = score.io
DEST = data.file(6088, "matched")


def report():
    a = io.load(data.DEST, PINS[6079])
    v = io.load(score.plan.DEST, PINS[6084])
    raw = io.load(score.actions.DEST, PINS[6085])
    z = io.load(score.DEST, PINS[6086])
    msg = a["messages"][12:]
    repeat = (msg[:, 2:, None] == msg[:, None, :2]).any(-1)
    target = z["target"]
    far = z["far"]
    bins = np.stack([repeat, ~repeat & ~far, ~repeat & far])
    if (repeat & far).any() or not np.all(bins.sum(0) == 1):
        raise ValueError("Unexpected repetition")
    pre = v["prob"] >= 0.5
    # Every probe used here was actually purchased in R6085.
    # The selector contributes only a position and its observed success.
    inspected = raw["probe"] == ""
    field = np.where(v["buy"][:, None], inspected[:, None, :, :, None], pre[:, :, None])
    success = field == target
    for j in range(8):
        np.testing.assert_array_equal(success[:, j, j], raw["exact"][:, j])
    before = pre == target
    grouped = np.stack([before[..., mask].sum(-1) for mask in bins], -1)
    damaged = (v["revision"] >= 0.5) == target
    same_message = msg[:, None, 2:] == msg[:, 2:, None]
    ambiguous = (same_message & (target[:, None, :] != target[:, :, None])).any(-1)
    return {
        "run": 6088,
        "registration": data.REG,
        "arms": score.plan.ARMS,
        "sources": [PINS[n] for n in (6079, 6084, 6085, 6086)],
        "layout": "Exploratory only. Matched order: model, initial reader, inspection selector, pair, case. Groups: exact historical text, novel near, novel far. No new interventions.",
    }, {
        "groups": bins,
        "groupCorrect": grouped,
        "matched": success,
        "before": before,
        "revisionCorrect": damaged,
        "ambiguous": ambiguous,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
