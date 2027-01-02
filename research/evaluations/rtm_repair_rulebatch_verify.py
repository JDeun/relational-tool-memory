"""R7365. Independent latent fault decisions, joint outcomes and arm-wise gates."""

import numpy as np
import rtm_repair_rulebatch_counts as counts
import rtm_repair_rulebatch_score as s
from rtm_repair_reproduce import compare
from rtm_repair_rulebatch_check import verify

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7365, "verify")


def gates(g, passed):
    ok = np.zeros((2, 2, 2), bool)
    gaps = np.empty((2, 2, 9, 8))
    for i, policy in enumerate((5, 6)):
        for j, base in enumerate(((0, 4), (5, 4))[i]):
            d = g[..., policy, 3] - g[..., base, 3]
            eligible = (d[:, 1].mean((1, 2)) >= 0.01 - 1e-12) & (
                d.mean(3).min((1, 2)) >= -0.01 - 1e-12
            )
            for k in range(8):
                eligible &= np.delete(d[:, 1], k, 2).mean((1, 2)) > 1e-12
            ok[i, :, j] = passed & eligible
        for k in range(-1, 8):
            keep = np.arange(8) != k
            values = g[:, :, :, keep, policy, :].mean((1, 2, 3))
            refs = np.stack(
                [
                    *values[:, :3].T,
                    *[values[:, j : j + 81].max(1) for j in (5, 86, 167)],
                    *values[:, 248:].T,
                ],
                1,
            )
            gaps[i, :, k + 1] = values[:, 3, None] - refs
    win = (
        (gaps[:, :, 0] >= 0.01 - 1e-12)
        & (gaps[:, :, 1:].min(2) > 1e-12)
        & passed[None, :, None]
    )
    win[:, :, 0] &= gaps[:, :, 0, 0] >= 0.03 - 1e-12
    return {"trust": ok, "internal": win, "gaps": gaps}


def audit(rows, plans, passed):
    prob, groups = [], []
    for (idx, raw, f), state in zip(rows, plans["state"], strict=True):
        verify(f, state)
        x = counts.reduce(f, state)
        prob.append(x)
        groups.append(counts.groups(idx, raw, x))
    return {
        "groups": np.stack(groups),
        "mix": np.stack(prob),
        **gates(groups[1], passed),
    }


def report():
    rows, plans, passed = s.inputs()
    for x, expected in zip(plans["inputs"], plans["known"], strict=True):
        table = [list(map(int, row.split())) for row in x.split("|")]
        assert [table[0], list(map(sum, table))] == [
            list(map(int, row.split())) for row in expected
        ]
    np.testing.assert_array_equal(plans["flips"], [0, 1, 1, 2])
    np.testing.assert_array_equal(plans["known"], plans["reference"][0])
    np.testing.assert_array_equal(plans["known"][:, ::-1], plans["reference"][-1])
    y = audit(rows, plans, passed)
    compare(io.load(s.DEST, PINS[7364]), y)
    previous = io.load(p.timing.once.DEST, PINS[7352])["groups"]
    fresh = io.load(p.timing.fresh.src.file(7358, "score"), PINS[7358])["groups"][0]
    for panel, data in enumerate([previous, fresh]):
        same = y["groups"][panel, :, 0, :, :, :5]
        for ref, observed in (
            (data[..., :4], same[..., :4]),
            (data[..., 6:], same[..., 5:]),
        ):
            np.testing.assert_allclose(observed, ref, atol=1e-12, rtol=0)
    return {
        "run": 7365,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7352, 7357, 7358, 7363, 7364)],
        "layout": "Integer posterior tests and independent outcome mixtures with matched reference controls. Previous independent outcomes verified again.",
    }, {
        "trust": y["trust"],
        "internal": y["internal"],
        "error": np.array(abs(y["mix"].sum(4) - 1).max()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
