"""R6269. Replay incorrect and corrected credits on identical releases."""

import numpy as np
import rtm_repair_credit_check as check
import rtm_repair_credit_detail as detail

data = detail.data
io = data.io
PINS = data.PINS
DEST = data.file(6269, "counter")


def report():
    a = io.load(data.notice.DEST, PINS[6254])
    y = io.load(detail.score.old.DEST, PINS[6259])
    b = io.load(data.DEST, PINS[6262])
    p = io.load(detail.policy.DEST, PINS[6265])
    measured = io.load(detail.score.DEST, PINS[6267])
    clean = p["choice"][:, :, 0]
    stale = clean[..., ::-1]
    restored = stale[..., ::-1]
    np.testing.assert_array_equal(clean, restored)
    axes = np.stack([clean, stale, restored, p["choice"][:, :, 6]], 2)
    success = check.expected(y["topic"], a["cases"], axes, b["hold"])
    np.testing.assert_allclose(
        success[:, :, 0], measured["success"][:, :, 0], atol=1e-12, rtol=0
    )
    held = b["family"] >= 3
    disagreements = (axes[:, :, 0] != axes[:, :, 3])[:, :, held].sum((-3, -2, -1))
    return {
        "run": 6269,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6254, 6259, 6262, 6265, 6267)],
        "layout": "Model, seed, clean/reversed/restored/direct. Damaged decisions are scored under the original audited outcome law. Disagreements count held decisions differing from the direct policy.",
    }, {
        "mean": success[:, :, :, held].mean((-3, -2, -1)),
        "disagreements": disagreements,
        "ceiling": np.asarray(check.ceiling(b["hold"])),
        "actions": axes,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
