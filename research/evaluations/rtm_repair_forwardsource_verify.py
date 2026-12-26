"""R7380. Independent observational law, 128 peer patterns and selection gates."""

import numpy as np
import rtm_repair_forwardsource_score as s
from rtm_repair_forwardsource_counts import counts
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = p.file(7380, "verify")
EPS = 1e-12


def verify(index, truth, f):
    r = counts(index, truth, f["raw"])
    x = r["groups"]
    delta = np.stack([x[..., 3] - x[..., i] for i in (0, 1, 2, 4, 5)], axis=-1)
    gaps = delta.mean(3)
    mean = gaps.mean(2)
    robust = (
        np.stack([np.delete(delta, g, axis=3).mean((2, 3)) for g in range(8)]).min(0)
        > EPS
    )
    valid = (
        (mean >= np.array([0.03, 0.03, 0.03, 0.01, 0.03]) - EPS)
        & robust
        & f["passed"][:, None, None]
    )
    priority = valid[..., :3].all(-1) & (gaps[..., 2] >= 0.01 - EPS).all(2)
    return {**r, "gaps": gaps, "priority": priority, "internal": valid[..., 3:].all(-1)}


def report():
    d, f = p.inputs()
    z = io.load(p.DEST, PINS[7378])
    np.testing.assert_array_equal(z["aligned"], np.tile([0, 1], (16, 1)))
    np.testing.assert_allclose(*z["observable"], rtol=0, atol=EPS)
    x = verify(d["index"], d["truth"], f)
    np.testing.assert_allclose(
        x["groups"][:, 2, ..., 3], x["groups"][:, 2, ..., 1], rtol=0, atol=EPS
    )
    compare(io.load(s.DEST, PINS[7379]), x)
    return {
        "run": 7380,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7378, 7379)],
        "layout": "Recount 128 peer agreement patterns and the eight observational states. Check symmetric first law, restoration by signed readout, copied-error collapse and decision gates.",
    }, {k: x[k] for k in ("source", "priority", "internal", "gaps")}


if __name__ == "__main__":
    io.save(DEST, *report())
