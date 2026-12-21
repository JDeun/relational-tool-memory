"""R7350. Reconstruct comparisons, correction decisions and independent mixtures."""

import numpy as np
import rtm_repair_ruletrust_score as s
from rtm_repair_reproduce import compare
from rtm_repair_ruletrust_check import verify
from rtm_repair_ruletrust_counts import reduce_votes

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7350, "verify")


def gates(g, passed):
    diff = g[..., 0, 5, None] - g[..., [1, 3], 5]
    trust = (
        (diff.mean((1, 2)) >= 0.01 - 1e-12)
        & (diff.mean(2).min(1) >= -0.01 - 1e-12)
        & passed[:, None]
    )
    rows = []
    for omit in range(-1, 8):
        keep = np.arange(8) != omit
        trust &= diff[:, :, keep].mean((1, 2)) > 1e-12
        means = g[:, :, keep, 0].mean((1, 2))
        control = np.stack(
            [
                *means[:, :3].T,
                means[:, 6:87].max(1),
                means[:, 87:168].max(1),
                means[:, 168:249].max(1),
                *means[:, 249:].T,
            ],
            1,
        )
        rows.append(means[:, 5, None] - control)
    gaps = np.stack(rows, axis=1)
    internal = (
        (gaps[:, 0] >= 0.01 - 1e-12) & (gaps[:, 1:].min(1) > 1e-12) & passed[:, None]
    )
    internal[:, 0] &= gaps[:, 0, 0] >= 0.03 - 1e-12
    return {"gaps": gaps, "trust": trust, "internal": internal}


def report():
    idx, v, f = s.inputs()
    verify(p.inputs(), f)
    y = reduce_votes(idx, v["raw"], f)
    y.update(gates(y["groups"], v["passed"]))
    weights = []
    for a, b in p.ENV:
        w = (1 - a) / 3
        weights.append(np.outer([a, w, w, w], [1 - b, b]))
    same = f["state"] == np.arange(4)[None, :, None, None, None]
    keep = np.einsum("ehb,esj,shbja->esa", weights, y["law"], same, optimize=True)
    y["edit"] = 1 - keep
    compare(io.load(s.DEST, PINS[7349]), y)
    good = io.load(s.base.DEST, PINS[7343])["groups"]
    np.testing.assert_allclose(y["groups"][:, 1::3, :, 3], good, atol=1e-12, rtol=0)
    return {
        "run": 7350,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7339, 7342, 7343, 7348, 7349)],
        "layout": "Independent enumeration and integer decisions, two-count law, all hidden and matched direct votes. No-edit center column agrees with R7343. Category when both past receipts and probe are correct.",
    }, {
        "category": f["category"][:, 0, 0],
        "trust": y["trust"],
        "internal": y["internal"],
        "sumError": np.array(abs(y["mix"].sum((2, 3)) - 1).max()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
