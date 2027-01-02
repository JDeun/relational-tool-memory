"""R8271. Independently check each history, policy, and report-specific gain."""

import numpy as np
import rtm_repair_memopeerfix_policy as p
from rtm_repair_memopeerfix_audit import audit
from rtm_repair_memopeerfix_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8271, "verify")


def report():
    src = p.base.p
    d = io.load(src.DEST, PINS[8254])
    h = io.load(p.DEST, PINS[8269])
    tab = io.load(p.base.DEST, PINS[8266])
    b = io.load(src.file(8258, "score"), PINS[8258])
    ref = io.load(p.base.file(8267, "score"), PINS[8267])
    z = io.load(p.file(8270, "score"), PINS[8270])
    for j, name in enumerate(src.MODELS):
        x = io.load(src.file(8255 + j, name), PINS[8255 + j])
        row = {k: v[j] if k == "index" else v[:, j] for k, v in h.items()}
        audit(x["emb"], d["bits"], d["train"], tab["choice"][j], row)
    r = check(
        tab["current"], h["reverse"], b["reply"], b["target"], b["keep"], b["group"], z
    )
    # Under a correct report, keeping the history matches R8267's current-only arm.
    np.testing.assert_array_equal(r["counts"][:, :, 0, 2], ref["counts"][:, :, 1])
    return {
        "run": 8271,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8254, 8255, 8256, 8258, 8266, 8267, 8269, 8270)],
        "layout": "Recompute nearest, exclude it from peer voting, then verify mixed rates and direct maxima.",
    }, r


if __name__ == "__main__":
    io.save(DEST, *report())
