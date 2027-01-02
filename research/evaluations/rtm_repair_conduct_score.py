"""R7310. Separate the signed evidence from the downstream response."""

import numpy as np
import rtm_repair_conduct_policy as p
from rtm_repair_reliant_audit import _vote

io, PINS = p.io, p.PINS
LOCK = "a80ff8c9610ad09811965ad6a48f03018841753a938b762fa7c7ff5614295525"
COMMIT = "a349587c1bf12b7d5ba5ba190aa3d4ccd2e70893"
DEST = p.file(7310, "score")
COLUMNS = (
    "nonzero",
    "aligned",
    "oddAligned",
    "lateAligned",
    "size",
    "middle",
    "late",
    "odd",
    "even",
    "signalAcc",
    "baseAcc",
    "middleAcc",
    "lateAcc",
    "gain",
    "loss",
)


def score(x, side, weight):
    if (
        x.shape != (4, 128, 2, 6)
        or side.shape != (128,)
        or weight.shape != (4, 128)
        or not np.isfinite(x).all()
        or not np.isin(side, (0, 1)).all()
        or not np.allclose(weight.sum(0), 1, rtol=0, atol=1e-12)
        or (weight < 0).any()
    ):
        raise ValueError("Invalid matched observations")
    r, b, y, n, l, _ = np.moveaxis(x, -1, 0)

    def avg(q):
        return np.sum(weight * q.mean(-1)) / 128

    def outcome(q):
        return 0.5 + (0.5 - side) * _vote(q[..., 0] - q[..., 1])

    def credit(z):
        return (z * weight).sum() / 128

    nz = avg(_vote(r) != 0)
    delta = (y - b, (y - n) / 2, l - b)
    same = [avg(_vote(r) * _vote(q) > 0) / nz if nz else 0 for q in delta]
    magnitude = [avg(abs(q)) for q in (r, y - b, l - b, (y - n) / 2, (y + n) / 2 - b)]
    a = [credit(outcome(q)) for q in (r, b, y, l)]
    shift = outcome(y) - outcome(b)
    return np.array(
        [
            nz,
            *same,
            *magnitude,
            *a,
            credit(shift.clip(min=0)),
            credit((-shift).clip(min=0)),
        ]
    )


def integrate(key, f, mass):
    w = p.prior.prev.dev.probabilities(mass).ravel()
    final = f["state"].reshape(-1, 16)[:, f["slot"]]
    post = np.stack([w @ (final == k) for k in range(4)])
    fixed = np.zeros_like(post)
    fixed[0] = 1
    return np.array(
        [[score(x, key, weights) for x in f["raw"]] for weights in (fixed, post)]
    )


def inputs():
    if LOCK != PINS[7309]:
        raise ValueError("Source changed")
    key = io.load(p.prior.src.DEST, PINS[7300])["index"][:, 2]
    mass = io.load(p.prior.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    return key, io.load(p.DEST, LOCK), mass


def report():
    return {
        "run": 7310,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7300, 7309)],
        "freeze": LOCK,
        "commit": COMMIT,
        "columns": COLUMNS,
        "layout": "Clean and inspected with unconditional writes. Conditional direction match undefined at zero coverage (stored zero).",
    }, {"results": integrate(*inputs())}


if __name__ == "__main__":
    io.save(DEST, *report())
