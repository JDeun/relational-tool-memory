"""R7128. Check the two optima, archive combinations and metrics separately."""

import numpy as np
import rtm_repair_orientfit_score as score
from rtm_repair_orientfit_check import features
from rtm_repair_orientfit_validate import validate

p = score.p
io, PINS = p.io, p.PINS
DEST = p.file(7128, "verify")


def recount(x):
    d = (x["orient"].sum(1) + 190) / 380
    n = 190 * 36
    t = x["ticket"]
    y = (n + t[:, :, ::2].sum((1, 2)) - t[:, :, 1::2].sum((1, 2))) / (2 * n)
    brier = np.square(1 - x["prob"]).sum(1) / 190

    def contrasts(skip):
        rows = [i for i in range(8) if i != skip]
        a, b, c = (v[rows].sum(0) / len(rows) for v in (d, y, brier))
        return [a[-1] - max(a[:-1]), b[-1] - max(b[:-1]), c[0] - c[1]]

    delta = np.array(contrasts(-1))
    leave = np.array([contrasts(g) for g in range(8)])
    ok = (delta >= np.array([0.01, 0.01, 0.005]) - 1e-12) & np.all(leave > 1e-12, 0)
    estimates = [d, y, brier, delta, leave]
    errors = np.array(
        [
            abs(a - x[k]).max()
            for k, a in zip(
                ("direction", "response", "brier", "delta", "leave"),
                estimates,
                strict=True,
            )
        ]
    )
    if not np.array_equal(ok, x["accepted"]) or not (errors < 1e-12).all():
        raise ValueError("Invalid transfer verdict")
    return errors


def report():
    fit = io.load(p.DEST, PINS[7126])
    summary = io.load(score.DEST, PINS[7127])
    error = validate(fit, summary)
    for j, bank in enumerate([*fit["gram"], summary["gram"]]):
        q = np.stack([features(p.separate(g)[0])[..., :4].sum(-1) * 4 for g in bank])
        freq = np.stack([(q > 0).sum(1), (q == 0).sum(1), (q < 0).sum(1)], -1)
        if not np.array_equal(freq, summary["counts"][j]) or not np.array_equal(
            q, summary["c"][j]
        ):
            raise ValueError("Incorrect conflict counts")
    return {
        "run": 7128,
        "registration": p.REG,
        "sources": [PINS[7126], PINS[7127]],
        "layout": "Independent evidence and score reconstruction, checks of both penalized gradients, grouped rates and leave-out contrasts.",
    }, {"errors": error, "recount": recount(summary), "accepted": summary["accepted"]}


if __name__ == "__main__":
    io.save(DEST, *report())
