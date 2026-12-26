"""R6278. Probe the selected operation and lock paired predictions."""

import numpy as np
import rtm_repair_notice_probe as previous
import rtm_repair_stream_policy as policy

io = policy.io
PINS = policy.PINS
data = policy.data
FREEZE = "1ca62fa69dd52da98df49227dfcfc5973b9d479e"
DEST = data.file(6278, "probe")


def report():
    a = io.load(data.DEST, PINS[6271])
    p = io.load(policy.DEST, PINS[6277])
    states = a["cases"]
    book = np.array(
        [data.tools.call(f, j, k, "probe") for f, j, k in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (
        (book[:, :, :, 0] == a["book"][:, :, :, 0]).any()
        or (book[:, :, 0, 1] == book[:, :, 1, 1]).any()
        or not (book[:, :, 0, 0] == book[:, :, 1, 0]).all()
    ):
        raise ValueError("Probe not identified")
    # One memoized branch per physical situation. Only the selected
    # operation is observed in each branch of the evaluation.
    answers = []
    predictions = np.empty((3, 2, 4, 4, 2), np.int8)
    for f, j, k in np.ndindex(3, 2, 4):
        result = data.tools.call(f + 3, j, int(states[k, j]), "probe")
        answers.append(result)
        for i, old in enumerate(states):
            predictions[f, j, i, k] = previous.decode(old, j, result, book[f + 3, j])
    family = a["family"][p["held"]] - 3
    pred = predictions[family[:, None, None], p["choice"]]
    return {
        "run": 6278,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6271, 6277)],
        "referenceCalls": 24,
        "probeCalls": 24,
        "layout": "Reference and probe receipts. Predictions by model, seed, policy, held notice, linkage, history, previous state pair, current state pair, operation.",
    }, {
        "book": book,
        "receipts": np.array(answers).reshape(3, 2, 4, 2),
        "prediction": pred,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
