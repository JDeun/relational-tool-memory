"""R7407. Split enumeration of the two groups of sixteen item signs."""

import numpy as np
import rtm_repair_keycluster_score as s
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = p.file(7407, "verify")


def count(d):
    def side(v):
        sums = np.array([0], dtype=np.int64)
        for x in v:
            sums = np.concatenate([sums + x, sums - x])
        return sums

    low = side(d[:16])
    high = np.sort(side(d[16:]))
    return (high.size - np.searchsorted(high, d.sum() - low, side="left")).sum()


def rebuild(z):
    v = z["votes"][:, 32:].reshape(2, 32, 2, 2, 2, 9)
    target = np.where(np.eye(2, dtype=bool), 1, -1)[None, None, None, :, :, None]
    credit = np.where(v == 0, 1, 2 * (v == target))
    points = credit.sum((2, 3, 4))
    perfect = np.all(credit == 2, axis=(2, 3, 4)).sum(1)
    delta = np.stack([points[:, :, 3] - points[:, :, i] for i in (0, 5, 1, 2)], -1)
    n = np.array([[count(a) for a in row.T] for row in delta])
    prob = n / 4294967296.0
    adjusted = (
        np.array(
            [
                max(t * (prob >= t).sum() for t in prob.flat if t <= value)
                for value in prob.flat
            ]
        )
        .clip(max=1)
        .reshape(2, 4)
    )
    mean = delta.mean(1) / 16
    robust = (
        np.stack([np.delete(delta, j, axis=1).mean(1) for j in range(32)]).min(0) > 0
    )
    good = (
        (mean >= np.array([0.05, 0.05, 0.01, 0.01]))
        & robust
        & z["passed"][:, None]
        & (adjusted <= 0.05)
    )
    per = credit.sum((1, 3, 4))
    for j, k in enumerate((0, 5)):
        good[:, j] &= (per[..., 3] > per[..., k]).all(1)
    return {
        "score": points,
        "complete": perfect,
        "diff": delta,
        "exceed": n,
        "adjusted": adjusted,
        "valid": good,
    }


def report():
    _, z = s.inputs()
    y = rebuild(z)
    compare(io.load(s.DEST, PINS[7406]), y)
    earlier = io.load(src.file(7403, "score"), PINS[7403])
    np.testing.assert_allclose(
        earlier["clean"].mean(2), y["score"] / 16, atol=1e-12, rtol=0
    )
    return {
        "run": 7407,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7403, 7405, 7406)],
        "layout": "Independent 16+16 exact tail enumeration, cross-check 32 item scores and all simultaneous comparisons.",
    }, {k: y[k] for k in ("complete", "adjusted", "valid")}


if __name__ == "__main__":
    io.save(DEST, *report())
