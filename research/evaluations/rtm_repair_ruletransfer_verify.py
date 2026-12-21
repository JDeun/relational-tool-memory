"""R7368. Verify source selection, opposite-panel gaps and paired wins and losses."""

import numpy as np
import rtm_repair_ruletransfer_score as s
from rtm_repair_ruletransfer_check import verify

io, PINS, p = s.io, s.PINS, s.p
DEST = p.file(7368, "verify")


def decompose(idx, raw, mix):
    changes = np.zeros((2, 12, 8, 2))
    for j, (g, lang, y) in enumerate(idx):
        v = raw[:, :, :, j]
        credit = np.where(v == 0, 0.5, v == 1 - 2 * y)
        diff = credit[..., 3] - credit[..., 250]
        w = mix[:, 2 * g + lang]
        for side, sign in enumerate((1, -1)):
            changes[:, :, g, side] += (
                np.einsum("mhb,ebh->me", np.clip(sign * diff, 0, 1), w) / 16
            )
    return changes


def report():
    g, mix, f, idx, votes = s.inputs()
    y = io.load(s.DEST, PINS[7367])
    verify(g, f, y)
    changes = np.stack(
        [decompose(i, r, m) for i, r, m in zip(idx, votes, mix, strict=True)]
    )
    np.testing.assert_allclose(changes, y["change"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        changes[..., 0] - changes[..., 1], g[..., 3] - g[..., 250], rtol=0, atol=1e-12
    )
    # The forward mean-winner case must reproduce R7361.
    from rtm_repair_ruletiming_score import DEST as previous

    scores = io.load(previous, PINS[7361])["groups"][1, ..., 0, 0, :]
    np.testing.assert_allclose(
        (scores[..., 0] - scores[..., 1]).mean((1, 2)),
        y["gap"][0, :, 0, 0],
        rtol=0,
        atol=1e-12,
    )
    return {
        "run": 7368,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (7339, 7351, 7352, 7354, 7357, 7358, 7361, 7366, 7367)
        ],
        "layout": "Independent tie-breaking, paired gains, omission and mean-winner transfer cross-check.",
    }, {
        "passed": y["passed"],
        "paired": changes.mean((2, 3)),
        "least": y["gap"][..., 1:].min(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
