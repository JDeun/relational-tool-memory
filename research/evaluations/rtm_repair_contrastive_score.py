"""R6491. Score the new gate on the same R6480 cases, as exploration."""

import numpy as np
import rtm_repair_contrastive_fit as fit

b = fit.b
v = b.prev
p = b.p
io = b.io
PINS = b.PINS
DEST = b.file(6491, "score")


def promote(rate, general, w, old):
    # Each gain of 3 paired successes is measured against the model's own joint gate.
    extra = rate[..., 2] - old[:, None, 2]
    ok = (
        (extra >= 3 / 48 - 1e-12)
        & (rate[..., 1] <= old[:, None, 1] + 1e-12)
        & (w["margin"][..., 0] >= 0.03 - 1e-12).all((-1, -2))
    )
    return np.stack(
        [
            ok,
            v.score.passed(rate, general),
            w["useful"].all((-1, -2)),
            w["unique"].all((-1, -2)),
        ],
        -1,
    )


def report():
    k, u, sign, _ = v.inputs()
    z = io.load(fit.DEST, PINS[6490])
    gate = z["open"][:, :, k["ix"]]
    general = z["open"][:, :, 96:].sum(-1)
    rate = v.score.rates(gate)
    literal = v.summarize(sign, k["off"], u["topic"])
    values = v.evaluate(gate, u["tickets"], literal, k["off"], u["topic"])[
        :, : len(fit.WEIGHT)
    ]
    w = v.verdict(values)
    limits = np.array(
        [[b.limits(row[k["ix"]], row[96:]) for row in model] for model in z["scores"]]
    )
    checks = promote(rate, general, w, k["rate"][:, 0])
    return {
        "run": 6491,
        "registration": b.REG,
        "sources": [PINS[i] for i in (6441, 6462, 6466, 6469, 6470, 6484, 6490)],
        "weights": fit.WEIGHT,
        "layout": "Model by midpoint penalty, gate metrics as R6484 and outcomes as R6485. Checks: candidate, intent, action and report preservation, unique gain. Limits as R6489.",
    }, {
        "gate": gate,
        "general": general,
        "rate": rate,
        "values": values,
        "limits": limits,
        "checks": checks,
        **w,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
