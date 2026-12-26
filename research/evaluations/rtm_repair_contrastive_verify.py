"""R6493. Recover standard ridge predictions and independently sweep tie groups."""

import numpy as np
import rtm_repair_contrastive_pair as diag

new = diag.new
b = diag.b
p = b.p
io = b.io
PINS = b.PINS
DEST = b.file(6493, "verify")


def sweep(paired, ordinary):
    x = np.concatenate([*paired, ordinary])
    order = np.argsort(-x, kind="stable")
    on = np.zeros(len(x), bool)
    best = np.zeros(5)
    peak = 0.5
    for j, i in enumerate(order):
        on[i] = True
        if j + 1 < len(x) and x[i] == x[order[j + 1]]:
            continue
        a, r = on[:48], on[48:96]
        n = int(a.sum())
        c = int((a & ~r).sum())
        peak = max(peak, (n + 48 - r.sum()) / 96)
        if r.sum() <= 2:
            best[:2] = np.maximum(best[:2], [n, c])
            if not on[96:].any():
                best[2:] = np.maximum(best[2:], [n, c, int(n >= 36 and c >= 34)])
    if not len(ordinary):
        best[2:] = -1
    rank = np.mean(
        [1.0 if a > r else 0.0 if a < r else 0.5 for a, r in zip(*paired, strict=True)]
    )
    return np.r_[best, rank, peak]


def report():
    raw = io.load(p.DEST, PINS[6483])
    k = io.load(b.prev.score.DEST, PINS[6484])
    w = io.load(b.prev.DEST, PINS[6485])
    init = io.load(b.DEST, PINS[6489])
    z = io.load(diag.fit.DEST, PINS[6490])
    t = io.load(new.DEST, PINS[6491])
    d = io.load(diag.DEST, PINS[6492])

    def all_limits(rows, has_contrast):
        return np.array(
            [
                [
                    sweep(
                        x[k["ix"]],
                        np.empty(0)
                        if has_contrast and p.GATES[i] == "contrast"
                        else x[96:],
                    )
                    for i, x in enumerate(g)
                ]
                for g in rows
            ]
        )

    errors = np.array(
        [
            np.max(abs(raw["scores"][:, 0] - z["scores"][:, 1])),
            np.max(abs(t["values"][:, 1] - w["values"][:, 0])),
            np.max(abs(all_limits(raw["scores"], True) - init["limits"])),
            np.max(abs(all_limits(z["scores"], False) - t["limits"])),
            np.max(abs(t["limits"][..., 5] - d["testRank"])),
        ]
    )
    np.testing.assert_allclose(errors, 0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(raw["open"][:, 0], z["open"][:, 1])
    train_ix, _ = diag.fit.pairs(io.load(p.data.DEST, PINS[6480]))
    np.testing.assert_allclose(
        d["oof"][:, 1], raw["oof"][:, train_ix], atol=1e-12, rtol=0
    )
    return {
        "run": 6493,
        "registration": b.REG,
        "sources": [PINS[n] for n in (6480, 6483, 6484, 6485, 6489, 6490, 6491, 6492)],
        "layout": "Max errors for joint-score equivalence, all outcome equivalence, sorted threshold sweep on old and new scores and paired diagnosis. Accept by penalty and criterion as in R6491 across both models.",
    }, {"errors": errors, "accept": t["checks"].all(0)}


if __name__ == "__main__":
    io.save(DEST, *report())
