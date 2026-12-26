"""R7353. Check bounded risks, single-use grids, and five-policy paired totals."""

import numpy as np
import rtm_repair_ruleonce_score as s
from rtm_repair_reproduce import compare
from rtm_repair_ruleonce_check import verify as controls
from rtm_repair_ruleonce_risk import verify as risk
from rtm_repair_ruletrust_counts import reduce_votes
from rtm_repair_ruletrust_verify import gates

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7353, "verify")


def combine(idx, old, f):
    segments = [
        reduce_votes(idx, f["raw"], {**old, "state": f["state"][..., ids]})
        for ids in ([0, 1, 2, 3], [4, 1, 2, 3])
    ]
    a, b = segments
    compare({"law": a["law"]}, {"law": b["law"]})
    mix = np.concatenate([a["mix"], b["mix"][..., :1]], axis=-1)
    g = np.concatenate([a["groups"], b["groups"][..., :1, :]], axis=-2)
    checks = []
    for seg in segments:
        h = seg["groups"].copy()
        h[..., 5] = h[..., 3]
        checks.append(gates(h, f["passed"]))
    same = f["state"] == np.arange(4)[None, :, None, None, None]
    weights = []
    for r, e in p.trust.ENV:
        w = (1 - r) / 3
        weights.append(np.outer([r, w, w, w], [1 - e, e]))
    edit = 1 - np.einsum("ehb,esj,shbja->esa", weights, a["law"], same, optimize=True)
    return {
        "law": a["law"],
        "mix": mix,
        "edit": edit,
        "groups": g,
        "gaps": np.stack([c["gaps"] for c in checks]),
        "trust": checks[1]["trust"],
        "internal": np.stack([c["internal"] for c in checks]),
    }


def report():
    idx, old, f = s.inputs()
    d, x, ref, _ = p.inputs()
    risk(f, old)
    for model, votes in zip(x, f["raw"], strict=True):
        controls(d, model, votes)
    np.testing.assert_array_equal(ref["passed"], f["passed"])
    np.testing.assert_array_equal(f["raw"][..., :6], ref["raw"][..., :6])
    y = combine(idx, old, f)
    compare(io.load(s.DEST, PINS[7352]), y)
    earlier = io.load(s.prev.DEST, PINS[7349])
    np.testing.assert_allclose(
        y["groups"][..., :4, :6], earlier["groups"][..., :6], rtol=0, atol=1e-12
    )
    return {
        "run": 7353,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7349, 7351, 7352)],
        "layout": "Independent history-only control reconstruction, integer branch counts, original policy agreement and gates for matched direct baselines.",
    }, {"internal": y["internal"], "trust": y["trust"], "worst": f["gain"].min(1)}


if __name__ == "__main__":
    io.save(DEST, *report())
