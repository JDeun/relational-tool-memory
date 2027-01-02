"""R7347. Verify the separate decisions and the shared action comparisons."""

import numpy as np
import rtm_repair_rulefactor_score as s
from rtm_repair_reproduce import compare
from rtm_repair_rulefactor_check import verify
from rtm_repair_rulefactor_counts import reduce_votes

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7347, "verify")


def shared(d, f):
    slot = d["index"][:, :2] @ np.array([2, 1])
    active = f["active"]
    np.testing.assert_array_equal(d["chosen"][:, 2], active)
    np.testing.assert_array_equal(f["score"][0, :, 0, :, 0], d["score"][0])
    for choice in range(3):
        for bad in range(2):
            actual = (
                f["score"][:, :, bad, :, 3]
                .transpose(0, 2, 1)[d["chosen"][slot, choice], np.arange(128)]
                .T
            )
            np.testing.assert_allclose(
                actual, d["score"][1 + choice + 3 * bad], rtol=0, atol=1e-12
            )


def report():
    d, f = s.inputs()
    err = verify(d, f)
    shared(d, f)
    y = reduce_votes(d["index"], f["active"], f["score"])
    compare(io.load(s.DEST, PINS[7346]), y)
    return {
        "run": 7347,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7339, 7345, 7346)],
        "layout": "Independent enumeration, shared-action check, mixture of votes and adoption gates. Survivors and supported are summed per action.",
    }, {
        "scoreError": np.array(err),
        "survivors": f["survivors"].sum(1),
        "supported": f["supported"].sum(1),
        "passed": y["passed"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
