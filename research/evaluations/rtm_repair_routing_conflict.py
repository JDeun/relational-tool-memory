"""R6471. Separate histories that agree on direction from those that conflict."""

import numpy as np
import rtm_repair_routing_score as score
from rtm_repair_ordered_conflict import partition

io = score.io
PINS = score.PINS
DEST = score.data.file(6471, "conflict")


def improvement(rate, split):
    gain = rate[:, :, 0] - rate[:, :, 2]
    ablate = rate[:, :, 0] - rate[:, :, score.policy.BLANK]
    diff = split[:, :, 0] - split[:, :, 2]
    check = np.stack(
        [
            gain >= 0.003 - 1e-12,
            diff[..., 0] >= 0.005 - 1e-12,
            diff[..., 1] >= -0.002 - 1e-12,
            ablate > 1e-12,
        ],
        -1,
    )
    return {
        "gain": gain,
        "difference": diff,
        "ablation": ablate,
        "checks": check,
        "improve": np.array(check.all()),
    }


def report():
    _, z, choices, c = score.inputs()
    v = io.load(score.sample.source.previous.score.channel.DEST, PINS[6412])
    y = io.load(score.DEST, PINS[6470])
    xy = v["part"][z["eval"]].sum(-1)
    split = partition(choices, y["topic"], c, xy)
    np.testing.assert_allclose(split.mean(-1), y["rate"], atol=1e-12, rtol=0)
    tests = improvement(y["rate"], split)
    return {
        "run": 6471,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6412, 6441, 6462, 6466, 6469, 6470)],
        "layout": "Last axis equal or opposite signs of the two frozen history direction estimates. Equal signs imply opposite actions across topics. Difference uses new minus original. Checks: overall, conflict, agreement and relevance ablation.",
    }, {"rate": split, **tests}


if __name__ == "__main__":
    io.save(DEST, *report())
