"""R7335. Independently reconstruct all target-pair transitions and histogram masses."""

import numpy as np
import rtm_repair_twinprobe_score as s
from rtm_repair_monitorfit_verify import benefits, direct
from rtm_repair_reproduce import compare
from rtm_repair_twinprobe_check import rebuild
from rtm_repair_twinprobe_counts import reduce_votes

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7335, "verify")


def independent(a, b):
    f = a[..., 2].swapaxes(2, 3)
    delta = np.stack(
        [f[..., 0] - x for x in (b[:, :, 0, :, 2], f[..., 1], f[..., 2])], -1
    )
    return {"delta": delta, "trust": benefits(delta), **direct(a)}


def report():
    frozen = io.load(p.DEST, PINS[7333])
    observed = p.p.observations()
    for k in observed:
        np.testing.assert_array_equal(observed[k], frozen[k])
    checks = rebuild(frozen["q"], frozen["matches"])
    compare({k: frozen[k] for k in checks}, checks)
    out = reduce_votes(*s.previous.panels(), checks["state"], p.p.ENV)
    ref = io.load(s.previous.DEST, PINS[7331])
    out.update(independent(out["accuracy"], ref["accuracy"]))
    np.testing.assert_allclose(
        out["accuracy"][:, :, 4], ref["accuracy"][:, :, 5], atol=1e-12, rtol=0
    )
    compare(io.load(s.DEST, PINS[7334]), out)
    return {
        "run": 7335,
        "registration": p.REG,
        "sources": [PINS[n] for n in sorted({*p.SOURCES, *s.SOURCES, 7334})],
        "layout": "Recomputed all histogram probabilities, joint edits, all direct settings, stable trust reference and gates. Last two environments do not determine acceptance.",
    }, {k: out[k] for k in ("trust", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())
