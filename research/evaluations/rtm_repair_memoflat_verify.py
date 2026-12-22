"""R7550. Replay the certificate from the original channel order."""

import numpy as np
import rtm_repair_memoflat_policy as p
from rtm_repair_apimemo_verify import _check

io, PINS = p.io, p.PINS
DEST = p.file(7550, "verify")


def verify(raw, z, y):
    status = np.zeros((2, 7, 2, 1024), np.int8)
    counts = np.zeros((2, 7, 3), np.int64)
    pairs = np.zeros((2, 7), np.int64)
    fixed = np.array([[2, 2], [0, 2]], dtype=float)
    for m, j, w in np.ndindex(2, 7, 2):
        different = np.zeros(1024, bool)
        uncertain = np.zeros(1024, bool)
        for k, c in enumerate((1, 3)):
            changed = raw[m]["scale"][j, 0, w, :, k] != fixed[m, k]
            different |= changed
            uncertain |= changed & (raw[m]["channels"][w, j, :, c] != 0)
        row = different.astype(np.int8) + uncertain
        status[m, j, w] = row
        counts[m, j] += np.bincount(row, minlength=3)
        pairs[m, j] += 512 - np.count_nonzero(uncertain[::2] | uncertain[1::2])
    _check(z, {"fixed": fixed, "status": status})
    result = {
        "counts": counts,
        "pairs": pairs,
        "complete": counts[..., 2] == 0,
        "prediction": (100 * pairs[:, :2].min(1) >= 99 * 1024),
    }
    _check(y, result)
    return result


def report():
    raw = [io.load(p.src.file(n, m), PINS[n]) for n, m in enumerate(p.src.MODELS, 7537)]
    return {
        "run": 7550,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7537, 7538, 7548, 7549)],
        "layout": "Check nonzero channels individually before counting the union of uncertain display orders.",
    }, verify(
        raw, io.load(p.DEST, PINS[7548]), io.load(p.file(7549, "score"), PINS[7549])
    )


if __name__ == "__main__":
    io.save(DEST, *report())
