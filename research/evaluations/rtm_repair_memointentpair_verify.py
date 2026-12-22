"""R8148. Replay neural and direct choices before the intervention checks."""

import numpy as np
import rtm_repair_memointentpair_data as p
from rtm_repair_memointentpair_check import check
from rtm_repair_memointentpair_raw import actions

io, PINS = p.io, p.PINS
DEST = p.file(8148, "verify")


def validate(x, y, m):
    a = x["amountLogits"]
    np.testing.assert_array_equal(y["selected"][m], x["selected"])
    np.testing.assert_array_equal(y["restored"][m], np.array_equal(a[:, 0], a[:, 8]))
    np.testing.assert_array_equal(
        y["general"][m], np.count_nonzero(x["generalMax"]) == 0
    )


def report():
    d = io.load(p.DEST, PINS[8143])
    y = io.load(p.file(8146, "policy"), PINS[8146])
    z = io.load(p.file(8147, "score"), PINS[8147])
    for m, name in enumerate(p.MODELS):
        x = io.load(p.file(8144 + m, name), PINS[8144 + m])
        validate(x, y, m)
        np.testing.assert_array_equal(x["keys"], d["keys"])
        raw = actions(x, d["keys"], d["train"], y["directMargin"][m])
        np.testing.assert_array_equal(raw, y["amount"][m])
    lane = d["keys"][512:1024:16, 3]
    allowed = d["allowed"][np.arange(32), :, :, lane, :]
    np.testing.assert_array_equal((allowed * np.arange(1, 9)).max(-1), d["target"])
    return {
        "run": 8148,
        "registration": p.REG,
        "sources": [PINS[i] for i in range(8143, 8148)],
        "layout": "Reconstructed service targets, independent ridge refits, all neural choices, selective flip and preservation rates, teacher diagnostics and gates.",
    }, check(
        y["amount"],
        d["keys"],
        d["match"],
        y["selected"],
        y["restored"],
        y["general"],
        z,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
