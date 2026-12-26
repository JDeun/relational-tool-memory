"""R8247. Recompute the query threshold and the counterfactual response tables."""

import numpy as np
import rtm_repair_memowritescope_policy as p
from rtm_repair_memowritescope_check import check
from rtm_repair_memowritescope_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8247, "verify")


def report():
    d = io.load(p.p.DEST, PINS[8239])
    h = io.load(p.DEST, PINS[8245])
    raw = io.load(p.p.file(8242, "policy"), PINS[8242])
    z = io.load(p.p.previous.file(8234, "score"), PINS[8234])
    score = io.load(p.file(8246, "score"), PINS[8246])
    base = np.empty((2, 128, 8, 2), bool)
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8240 + j, name), PINS[8240 + j])
        g = replay(x["trainQuery"], x["testQuery"], x["generalQuery"], d["trainGroup"])
        for k, a in g.items():
            saved = h[f"center_{name}"] if k == "center" else h[k][j]
            np.testing.assert_allclose(a, saved, atol=1e-12, rtol=0)
        for i, y in enumerate(z["reply"][j]):
            choices = g["allow"][8 * i : 8 * i + 8]
            for report in (0, 1):
                slot = raw["actions"][j, i, report, :, 0]
                off = raw["actions"][j, i, report, :, 8]
                out = slot.copy()
                out[~choices] = off[~choices]
                np.testing.assert_array_equal(
                    h["paths"][j, i, report], np.stack([out, slot, off], axis=-1)
                )
            base[j, i] = raw["actions"][j, i, y][:, [0, 8]]
    return {
        "run": 8247,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8234, 8239, 8240, 8241, 8242, 8245, 8246)],
        "layout": "Independently leave each training family out, route both possible replies and recompute exact damage and gate eligibility.",
    }, check(
        h["allow"],
        raw["top"],
        raw["kl"],
        base,
        z["target"],
        z["keep"],
        z["group"],
        score,
    )


if __name__ == "__main__":
    io.save(DEST, *report())
