"""R6134. Pair-weighted effects with explicit empty and low-support flags."""

import numpy as np
import rtm_repair_cue_effects as effects

PINS = effects.PINS
io = effects.io
DEST = effects.group.plan.file(6134, "cue-score")


def summarize(a):
    valid = a["valid"][:, None, None]
    n = valid.sum(-1)
    x = a["pairMean"]
    mean = (x * valid).sum(-1) / np.maximum(n, 1)
    ss = (((x - mean[..., None]) ** 2) * valid).sum(-1)
    se = np.sqrt(ss / np.maximum(n * (n - 1), 1))
    enough = n[:, 0, 0] >= 12
    passed = (
        (mean[:, 0] >= 0.05)
        & (mean[:, 0] > 2 * se[:, 0])
        & (mean[:, 2] >= -1e-12)
        & enough[:, None]
    )
    return {
        "mean": mean,
        "se": se,
        "pairs": n[:, 0, 0],
        "enough": enough,
        "passed": passed,
        "candidate": passed[:, :, 2],
    }


def report():
    a = io.load(effects.DEST, PINS[6133])
    z = summarize(a)
    return {
        "run": 6134,
        "registration": effects.cues.REG,
        "source": PINS[6133],
        "groups": effects.cues.GROUPS,
        "layout": "Only pairs with at least one corresponding request enter mean/SE. Empty mean or undefined SE stored as zero and never counted as sufficient evidence.",
        "candidate": z["candidate"].all(0).tolist(),
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
