"""R6685. Diagnose the two objectives, without adapting any reader."""

import numpy as np
import rtm_repair_obedience_bound as bound

prev = bound.prev
io = bound.io
PINS = bound.PINS
DEST = prev.file(6685, "check")


def report():
    x = io.load(prev.DEST, PINS[6683])
    y = io.load(bound.DEST, PINS[6684])
    np.testing.assert_array_equal(y["limit"], bound.LIMIT)
    path = x["path"]
    rate = path[:, :, 1, ..., 3].mean(-1)
    upper = y["certificate"][..., 1, 0]
    excess = rate - upper
    if (rate > y["certificate"][..., -1, 0] + 1e-12).any():
        raise ArithmeticError("Oracle violated")
    shift = x["mean"][:, 1, :, 0] - x["mean"][:, 0, :, 0]
    passed = np.array(
        [(shift[:, 0] < -1e-12).any(), (excess[:, :, 0].mean(1) > 1e-12).any()]
    )
    return {
        "run": 6685,
        "registration": prev.REG,
        "sources": [PINS[6683], PINS[6684]],
        "layout": "Priority change per model and condition. Internal excess above the 1% oracle per model, seed, condition, population. Predicted signs use the strong condition averaged over seeds. Positive excess rules out matching that reward at the stated compliance level.",
    }, {"matchDelta": shift, "excess": excess, "predicted": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
