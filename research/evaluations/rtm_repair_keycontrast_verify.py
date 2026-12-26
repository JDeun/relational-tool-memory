"""R7398. Recount contrasts, paired tests and full sign-reversal controls."""

import numpy as np
import rtm_repair_keycontrast_score as s
from rtm_repair_keycontrast_counts import reconstruct
from rtm_repair_reproduce import compare

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7398, "verify")


def recount(votes, null):
    v = votes.reshape(2, 32, 2, 2, 2, 9)
    first = v[:, :, :, 0, 0] - v[:, :, :, 0, 1]
    second = v[:, :, :, 1, 1] - v[:, :, :, 1, 0]
    g = 0.5 + (first + second) / 8
    y = null.reshape(2, 32, 2, 2, 256)
    control = 0.5 + (y[:, :, :, 0] - y[:, :, :, 1]).mean((1, 2)) / 4
    d = np.stack([g[..., 5] - g[..., i] for i in [3, 2, 6]], axis=-1)
    avg = d.mean(2).mean(1)
    omitted = np.stack([np.delete(d, k, axis=1).mean((1, 2)) for k in range(32)])
    good = (avg >= np.array([0.05, 0.01, 0.01]) - 1e-12) & (omitted.min(0) > 1e-12)
    used = good[:, 0] & (g[..., 5].mean(1) > 0.5 + 1e-12).all(-1)
    hit = np.stack(
        [
            np.stack(
                [
                    np.bincount(
                        (a[:, 0, i] * np.tile([1, -1], 64) + 1).astype(int), minlength=3
                    )
                    for i in (2, 5)
                ]
            )
            for a in votes
        ]
    )
    return {
        "groups": g,
        "null": control,
        "directions": hit,
        "atLeast": np.sum(control >= control[:, :1], 1),
        "gaps": avg,
        "used": used,
        "internal": used & good[:, 1:].all(1),
        "transfer": g[..., 8].mean(1) >= 0.55 - 1e-12,
    }


def report():
    d, x, old = p.inputs()
    _, f = s.inputs()
    for j, r in enumerate(x):
        v, u = reconstruct(d["route"], r["logits"], r["hidden"], old["selected"][j])
        np.testing.assert_array_equal(v, f["votes"][j])
        np.testing.assert_array_equal(u, f["null"][j])
    z = recount(f["votes"], f["null"])
    np.testing.assert_allclose(
        z["groups"][..., 6].mean((1, 2)), z["null"][:, 0], rtol=0, atol=1e-12
    )
    compare(io.load(s.DEST, PINS[7397]), z)
    return {
        "run": 7398,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7396, 7397)],
        "layout": "Full SVD replay, within and across language votes, score and calibration reversal controls.",
    }, {k: z[k] for k in ("used", "internal", "transfer", "directions", "atLeast")}


if __name__ == "__main__":
    io.save(DEST, *report())
