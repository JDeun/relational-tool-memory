"""R6461. Check reversal pairs, extra reads and all decision rewards."""

import numpy as np
import rtm_repair_odd_score as score
from test_repair_ordered_reference import reference

policy = score.policy
core = policy.core
io = policy.io
PINS = policy.PINS
DEST = policy.file(6461, "verify")


def report():
    a, z, _, c = core.inputs()
    p = io.load(policy.DEST, PINS[6457])
    y = io.load(core.DEST, PINS[6452])
    r = io.load(score.DEST, PINS[6458])
    previous = core.sample.source.previous.score
    v = io.load(previous.channel.DEST, PINS[6412])
    points = io.load(previous.prior.DEST, PINS[6402])["point"]
    parts = v["part"][z["eval"]]
    np.testing.assert_array_equal(parts, -parts[:, :, ::-1])
    post = np.stack(
        [
            io.load(core.data.file(6449 + j, "apply-" + name), PINS[6449 + j])[
                "margin"
            ][:, :, 0]
            for j, name in enumerate(core.policy.MODELS)
        ]
    )
    contrast = post.reshape(*post.shape[:-1], -1, 4)[
        ..., np.array([3, 2, 1, 0])
    ].reshape(post.shape)
    errors = np.array(
        [
            abs(p["even"] + p["odd"] - post).max(),
            abs(p["even"] - p["odd"] - contrast).max(),
        ]
    )
    choices = p["choice"].reshape(*p["choice"].shape[:-1], 2, 512, 4)
    direct = reference(choices, y["topic"], a["family"], points, c)
    diff = abs(direct - r["rate"])
    np.testing.assert_allclose(errors, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(diff, 0, atol=1e-12, rtol=0)
    active = p["agree"].reshape(2, -1)
    reads = np.stack([1 + active.mean(-1), 1 + (~active).mean(-1), np.full(2, 2)], -1)
    np.testing.assert_allclose(reads, np.tile([1.5, 1.5, 2.0], (2, 1)), atol=0, rtol=0)
    return {
        "run": 6461,
        "registration": policy.REG,
        "sources": [
            PINS[n]
            for n in (6402, 6412, 6441, 6445, 6448, 6449, 6450, 6451, 6452, 6457, 6458)
        ],
        "layout": "Errors reconstructing the two raw margins, absolute differences to direct outcome enumeration, online final-layer read counts for agreement-only, conflict-only and always-odd.",
    }, {"reconstruction": errors, "diff": diff, "reads": reads}


if __name__ == "__main__":
    io.save(DEST, *report())
