"""R6616. Distinguish errors of criterion order, ordinal cue and both."""

import numpy as np
import rtm_repair_criteria_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6616, "factor")


def report():
    z = io.load(score.data.DEST, PINS[6611])
    u = io.load(score.policy.DEST, PINS[6614])
    y = io.load(score.DEST, PINS[6615])
    p = u["components"][:, :, z["restore"], 1:].swapaxes(2, 3)
    label = np.stack(np.indices((2, 2)), axis=-1) == 0
    errors = (p >= 0) != label
    if np.any(p == 0):
        raise ValueError("Ambiguous component sign")
    first, second = np.moveaxis(errors, -1, 0)
    np.testing.assert_array_equal(first == second, y["correct"][:, [2, 4, 6]])
    stats = np.stack(
        [~first, ~second, first & second, first & ~second, second & ~first], -1
    )
    rates = np.stack(
        [stats[:, :, :, z["language"] == i].mean((3, 4, 5)) for i in range(2)], 3
    )
    return {
        "run": 6616,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6611, 6614, 6615)],
        "metrics": [
            "orderCorrect",
            "cueCorrect",
            "bothWrong",
            "orderOnlyWrong",
            "cueOnlyWrong",
        ],
        "layout": "By model, feature, wording, language and metric. Both signs wrong still yields the correct product. Per-issue errors retained separately.",
    }, {"errors": errors, "rates": rates}


if __name__ == "__main__":
    io.save(DEST, *report())
