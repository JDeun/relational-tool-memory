"""R5961. Publish only shuffled, unlabelled release notices for inference."""

import numpy as np
import rtm_dispatch_examples as dev
import rtm_dispatch_holdout as held
import rtm_dispatch_plan as prior

REG = "8a75dbbbd314391533c09f0b5b5393ed333c6ae6"
DEST = prior.data.file(5961, "dispatch-text")
io = prior.io


def order():
    rng = np.random.default_rng(596101)
    return rng.permutation(208), rng.permutation(104)


def report():
    notices = np.asarray((*dev.TRAIN, *dev.CALIBRATION, *held.PAIRS))
    if (
        tuple(map(len, (dev.TRAIN, dev.CALIBRATION, held.PAIRS))) != (20, 8, 24)
        or notices.shape != (52, 2)
        or len(set(notices.ravel())) != 104
    ):
        raise ValueError("Invalid release set")
    roles = ("sender", "receiver")
    displays = np.array(
        [
            f"Release note: {s}\nWhich endpoint changed?\nA. {roles[i]}\nB. {roles[1 - i]}\nAnswer:"
            for s in notices.ravel()
            for i in range(2)
        ]
    )
    records = np.asarray(
        [f"Release note: {s}\nChanged endpoint:" for s in notices.ravel()]
    )
    a, b = order()
    return {
        "run": 5961,
        "registration": REG,
        "axes": "Unlabelled displays and individual notices shuffled separately.",
    }, {"prompts": displays[a], "records": records[b]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
