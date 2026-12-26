"""R6711. Score frozen readers and measure observational equivalence."""

import numpy as np
import rtm_repair_rebind_predict as pred
from rtm_repair_drift_score import edge

src = pred.src
io = src.io
PINS = src.PINS
DEST = src.file(6711, "score")
FREEZE = "991ce862dea0bf86c8498474efec7ff0a4872046"


def mean(x, mask):
    if (
        mask.dtype.kind != "b"
        or x.shape[-mask.ndim :] != mask.shape
        or not mask.any(-1).all()
    ):
        raise ValueError("Empty phase or scoring shape mismatch")
    return (x * mask).sum(-1) / mask.sum(-1)


def gap(a, b):
    """Perfect mechanism information minus one common decision with equal priors."""
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid pair")
    return 0.21375 * (abs(a) + abs(b) - abs(a + b)) / 2


def report():
    w = io.load(src.DEST, PINS[6709])
    u = io.load(pred.DEST, PINS[6710])
    dist = src.old.load(6441, "source-mass")
    topic = src.old.load(6596, "replica-score")["topic"][w["ticket"]]
    q = src.old.load(6591, "replica-trust")["q"][:, w["ticket"]]
    coeff = np.stack([edge(dist, x, topic) for x in w["clean"]])
    on = w["onset"][..., None]
    off = w["end"][..., None]
    t = np.arange(720)
    middle = (t >= on) & (t < off)
    settled = (t >= on + 48) & (t < off)
    after = (t >= off) & (t < off + 48)
    pay = 0.61375 + 0.21375 * u["action"] * coeff
    mass = np.moveaxis(u["prob"], -1, 1)
    signed = np.divide(
        dist["delta"],
        dist["mass"],
        out=np.zeros_like(dist["delta"]),
        where=dist["mass"] > 0,
    )
    group = np.arange(2)[:, None, None, None]

    def mixed(k):
        a = signed[group, w["clean"][k]]
        return q * a[..., 0] - (1 - q) * a[..., 1]

    a, b = mixed(1), mixed(4)
    return {
        "run": 6711,
        "registration": src.REG,
        "freeze": PINS[6710],
        "commit": FREEZE,
        "sources": [PINS[k] for k in (6441, 6591, 6596, 6709, 6710)],
        "rules": pred.RULES,
        "layout": "Expected reward by frozen reader, rule, mechanism, group, path. Full stream, changed segment, first 48 after recovery. Mass by mechanism, hypothesis, group, path. Information gaps give priority to an oracle or use q as a hypothetical priority distribution. Equal weights per path, then per group.",
    }, {
        "full": pay.mean(-1),
        "middle": mean(pay, middle),
        "after": mean(pay, after),
        "settled": mean(mass, settled),
        "returned": mean(mass, after),
        "marginal": mean(np.moveaxis(u["marginal"], -1, 1), settled),
        "error": mean(w["damage"].mean(-1), middle),
        "priorityGap": mean(gap(coeff[1], coeff[4]), middle),
        "mixedGap": mean(gap(a, b), middle),
        "disagreement": mean(np.sign(a) != np.sign(b), middle),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
