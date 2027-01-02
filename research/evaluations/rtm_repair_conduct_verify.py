"""R7311. Verify physical signals, direction matching, and credit accounting."""

import numpy as np
import rtm_repair_conduct_score as s
from rtm_repair_conduct_check import rebuild, reduce_rows
from rtm_repair_queryfit_counts import _weights
from rtm_repair_reproduce import compare

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7311, "verify")


def aggregate(key, raw, orientation, slot, mass):
    w = _weights(mass)
    routed = orientation.reshape(len(w), 16)
    freq = np.array([np.bincount(col, weights=w, minlength=4) for col in routed.T])
    post = freq[slot].T
    fixed = np.tile(np.array([1.0, 0.0, 0.0, 0.0])[:, None], (1, 128))
    return np.array([[reduce_rows(x, key, a) for x in raw] for a in (fixed, post)])


def report():
    data, _, _, raws = p.prior.inputs()
    old = io.load(p.prior.DEST, PINS[7303])
    key, f, mass = s.inputs()
    raw = np.stack([rebuild(data, r) for r in raws])
    np.testing.assert_allclose(raw, f["raw"], atol=1e-10, rtol=0)
    slot = 2 * data["index"][:, 0] + data["index"][:, 1]
    np.testing.assert_array_equal(slot, f["slot"])
    np.testing.assert_array_equal(old["state"], f["state"])
    result = aggregate(key, raw, old["state"], slot, mass)
    compare(io.load(s.DEST, PINS[7310]), {"results": result})
    np.testing.assert_allclose(
        result[..., 11] - result[..., 10],
        result[..., 13] - result[..., 14],
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 7311,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7160, 7309, 7310)],
        "layout": "Independent aggregation and matched signal difference.",
    }, {"maxError": np.array(abs(raw - f["raw"]).max())}


if __name__ == "__main__":
    io.save(DEST, *report())
