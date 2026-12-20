"""R6314. After scoring, isolate agreement and conflict relative to direct trust."""

import numpy as np
import rtm_repair_offset_score as score
import rtm_repair_scope_limit as limit

io = score.io
data = score.data
PINS = score.PINS
DEST = data.file(6314, "detail")


def report():
    x = io.load(score.policy.DEST, PINS[6309])
    y = io.load(score.DEST, PINS[6311])
    a = io.load(data.DEST, PINS[6304])
    law = y["law"]
    mass = law.sum(-1).mean(0)
    method = x["choice"][:, :, 0]
    raw = x["choice"][:, :, 5]
    b = limit.bound(method, raw, a["cases"], law)
    agree = a["cases"][:, 0] == a["cases"][:, 1]
    masks = (agree, ~agree)
    groups = np.stack([y["success"][..., m, :].mean((3, 4, 5)) for m in masks], -1)
    gap = groups[:, :, 0] - groups[:, :, 5]
    flip = np.stack(
        [((method[..., m, :] != raw[..., m, :]) @ mass).mean((-1, -2)) for m in masks],
        -1,
    )
    reversed_link = (x["choice"] == x["choice"][..., ::-1, :]) @ mass
    np.testing.assert_allclose(
        gap.mean(-1), y["pooled"][:, :, 0] - y["pooled"][:, :, 5], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        flip.mean(-1), b["disagree"].mean(-1), atol=1e-12, rtol=0
    )
    truth = 1 - 2 * y["topic"]
    np.testing.assert_allclose(
        (b["zero"] * truth).mean(-1), gap.mean(-1), atol=1e-12, rtol=0
    )
    return {
        "run": 6314,
        "postHoc": PINS[6311],
        "sources": [PINS[n] for n in (6304, 6309, 6311)],
        "layout": "Group success by model, seed, arm and equal vs opposite memory linkages. Gap and disagreement relative to the unadjusted direct comparison. Ceiling fixed across all settings except ticket labels. Nonflip records unchanged choices when both memory links reverse.",
    }, {
        "groups": groups,
        "gap": gap,
        "different": flip,
        "ceiling": b["ceiling"],
        "nonflip": reversed_link.mean((-1, -2)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
