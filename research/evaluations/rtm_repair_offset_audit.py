"""R6312. Test recovery, inactive routing and forced irrelevant experience."""

import numpy as np
import rtm_repair_center_verify as old
import rtm_repair_offset_score as score
import rtm_repair_stream_check as ref

policy = score.policy
data = score.data
io = data.io
PINS = data.PINS
DEST = data.file(6312, "audit")


def report():
    a = io.load(data.DEST, PINS[6304])
    b = io.load(policy.scope.previous.train.DEST, PINS[6274])
    x = io.load(policy.DEST, PINS[6309])
    y = io.load(score.DEST, PINS[6311])
    trace = io.load(data.stream.DEST, PINS[6271])
    edit = old.edit(trace, b)
    values = x["scores"][:, :, 0]
    stages = np.stack([values[..., ix] for ix in edit])
    np.testing.assert_array_equal(stages[0], stages[2])
    choices = stages < 0
    recovery = ref.expected(y["topic"], a["cases"], choices, y["law"])
    np.testing.assert_allclose(recovery[0], y["success"][:, :, 0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(recovery[0], recovery[2])
    general = []
    for i, name in enumerate(policy.NAMES):
        _, u = policy.models(i, name)
        general.append(
            np.stack(
                [
                    u["ordinary_count"],
                    u["ordinary_flipCount"],
                    u["ordinary_lostCount"],
                    u["ordinary_gainedCount"],
                ],
                -1,
            )
        )
    semantic = (y["semantic"] < 0) == y["topic"]
    primary, earlier = semantic[:, :, 0], semantic[:, :, 1]
    changes = np.stack([(primary & ~earlier).sum(-1), (earlier & ~primary).sum(-1)], -1)
    disagree = x["choice"] != x["choice"][:, :, :1]
    mass = y["law"].sum(-1).mean(0)
    return {
        "run": 6312,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6271, 6274, 6304, 6307, 6308, 6309, 6311)],
        "layout": "Recovery clean, latest receipt reversed, corrected by model, seed, world. Ordinary counts by model, seed, condition (original, off, forced) then both right, either answer flipped, lost and gained. Topic changes fixed and broken relative to prior.",
    }, {
        "recovery": recovery.mean((-3, -2)),
        "edits": (choices[0] != choices[1]).sum((-3, -2, -1)),
        "ordinary": np.stack(general),
        "changed": changes,
        "disagreement": (disagree @ mass).mean((-1, -2)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
