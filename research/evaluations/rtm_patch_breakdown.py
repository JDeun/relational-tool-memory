"""R6010. Post hoc separation of action agreement from squared probability error."""

import numpy as np
import rtm_patch_score as s

d = s.d
DEST = d.file(6010, "patch-breakdown")


def measure(v, r):
    perm = np.argsort(s.plan.feed.source.base.mix())
    ids = np.r_[perm, 96 + perm]
    x = v["sender"][..., ids].reshape(2, 9, 2, 4, 48, 4)
    if not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Invalid forecast")
    # Among targets with a single changed endpoint, predict that it was the sender.
    mass = r["mass"]
    risk = (
        np.einsum("mabhnd,wbhd->mawn", x**2, mass[..., 1])
        + np.einsum("mabhnd,wbhd->mawn", (1 - x) ** 2, mass[..., 2])
    ) / (0.7 * 16)
    decisions = v["decisions"]
    differs = (decisions != decisions[:, 3:4]).any(-1).sum((2, 3, 4, 5))
    changed = (decisions[:, :, 0] != decisions[:, :, 1]).any(-1).sum((2, 3, 4))
    # Interpolate between a fully accurate and a fully wrong routed reference.
    cases = np.stack([s.weights(0.25, e, False) for e in (0, 1)])
    costs = s.cost(r["status"], cases)[0].mean(-1)
    focus = costs[:, 8, 0]
    slope = costs[:, 0, 1] - costs[:, 0, 0]
    cross = (focus - costs[:, 0, 0]) / slope
    return {
        "loss": risk,
        "mean": risk.mean(-1),
        "differs": differs,
        "changed": changed,
        "absDiff": abs(x - x[:, 3:4]).mean((2, 3, 4, 5)),
        "endpoints": costs,
        "cross": cross,
    }


def report():
    v = d.io.load(s.plan.DEST, d.PINS[6008])
    r = d.io.load(s.DEST, d.PINS[6009])
    return {
        "run": 6010,
        "registration": s.plan.feed.REG,
        "postHoc": True,
        "sources": [d.PINS[n] for n in (6008, 6009)],
        "axes": "Loss conditional on a mismatch before target inspection: model,arm,scenario,situation. Cross is the fixed policy break-even reference error against focused ignore.",
    }, measure(v, r)


if __name__ == "__main__":
    d.io.save(DEST, *report())
