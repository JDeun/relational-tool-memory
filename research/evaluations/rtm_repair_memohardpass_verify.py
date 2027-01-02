"""R8265. Rebuild the compatible one-hot decision path by path."""

import numpy as np
import rtm_repair_memohardpass_policy as p
from rtm_repair_memohardpass_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8265, "verify")


def report():
    b = io.load(p.p.file(8257, "policy"), PINS[8257])
    base = io.load(p.p.file(8258, "score"), PINS[8258])
    s = io.load(p.stale.DEST, PINS[8260])
    h = io.load(p.DEST, PINS[8263])
    z = io.load(p.file(8264, "score"), PINS[8264])
    a = np.empty((2, 2, 128, 8, 28), bool)
    for m, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8255 + m, name), PINS[8255 + m])
        raw = x["logits"].reshape(128, 8, 2, 14, 2).argmax(-1)
        for i, bit in enumerate(base["reply"][m]):
            for j in (0, 1):
                r = h["actions"][j, m, i, bit]
                controls = (
                    s["margins"][m, i, bit] if j else b["margins"][m, i, bit, :, 9:]
                )
                direct = b["topRule"][m, i, bit, :, 12 + j]
                np.testing.assert_equal(direct[(~base["keep"][m, i]).argmax()], bit)
                same = np.column_stack(
                    (
                        raw[i, :, bit, 12 + j],
                        raw[i, :, bit, 9 * j],
                        raw[i, :, bit, 10 if j else 4],
                        direct,
                        controls > 0,
                    )
                )
                np.testing.assert_array_equal(same, r)
                a[j, m, i] = same
    return {
        "run": 8265,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8255, 8256, 8257, 8258, 8260, 8263, 8264)],
        "layout": "Recheck selected rule compatibility and row-wise agreement under clean and flipped histories.",
    }, check(a, base["target"], base["keep"], base["group"], z)


if __name__ == "__main__":
    io.save(DEST, *report())
