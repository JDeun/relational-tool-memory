"""R6549. Freeze all direct, fixed and internal choices with posterior weights."""

import numpy as np
import rtm_repair_drift_belief as belief
import rtm_repair_drift_policy as policy

PINS = policy.PINS
io = policy.io
data = policy.data
DEST = data.file(6549, "alternative")


def report():
    z = io.load(policy.trust.DEST, PINS[6536])
    a = io.load(data.DEST, PINS[6532])
    v = io.load(policy.stream.mass.previous.score.channel.DEST, PINS[6412])
    co = io.load(policy.prior.DEST, PINS[6451])
    parts = v["part"][z["observed"]]
    w = io.load(belief.DEST, PINS[6546])["weight"]
    choice = []
    for j, name in enumerate(policy.trust.MODELS):
        u = io.load(data.file(6547 + j, "apply-" + name), PINS[6547 + j])
        old = io.load(data.file(6537 + j, "apply-" + name), PINS[6537 + j])
        for k in ("base", "features", "scale", "pure"):
            np.testing.assert_allclose(u[k], old[k], rtol=0, atol=1e-5)
        ref = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        text = policy.prior.readers(u, ref, a["family"], co["coef"][j])
        xy = (parts[None] * w[j, ..., None]).sum(-1)
        choice.append(
            policy.decisions(u, text, z["gate"][j], z["q"][j], z["ticket"], xy)
        )
    return {
        "run": 6549,
        "registration": belief.REG,
        "sources": [
            PINS[i]
            for i in (6412, 6431, 6432, 6451, 6532, 6536, 6537, 6538, 6546, 6547, 6548)
        ],
        "heads": policy.HEADS,
        "layout": "R6539 layout with a single alternative update. Same captures, parameters and purchased replies. Checked prewrite and fixed-input outputs.",
    }, {"choice": np.stack(choice)}


if __name__ == "__main__":
    io.save(DEST, *report())
