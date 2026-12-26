"""R6555. Lock single channel and sum-only interventions at read time."""

import numpy as np
import rtm_repair_drift_belief as belief
import rtm_repair_drift_channels as channels
import rtm_repair_drift_policy as policy

PINS = policy.PINS
io = policy.io
data = policy.data
DEST = data.file(6555, "ablate")


def report():
    z = io.load(policy.trust.DEST, PINS[6536])
    a = io.load(data.DEST, PINS[6532])
    v = io.load(policy.stream.mass.previous.score.channel.DEST, PINS[6412])
    co = io.load(policy.prior.DEST, PINS[6451])
    arms = io.load(channels.DEST, PINS[6552])["arms"]
    parts = arms[:, z["observed"]]
    w = io.load(belief.DEST, PINS[6546])["weight"]
    choice = []
    for j, name in enumerate(policy.trust.MODELS):
        u = io.load(data.file(6553 + j, "apply-" + name), PINS[6553 + j])
        old = io.load(data.file(6547 + j, "apply-" + name), PINS[6547 + j])
        for k in ("base", "features", "scale", "pure"):
            np.testing.assert_allclose(u[k], old[k], rtol=0, atol=1e-5)
        ref = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        text = policy.prior.readers(u, ref, a["family"], co["coef"][j])
        xy = (parts * w[j, ..., None]).sum(-1)
        reference = (v["part"][z["observed"]] * w[j, 0, ..., None]).sum(-1)
        np.testing.assert_allclose(xy[2], reference, atol=1e-12, rtol=0)
        # Use identical arithmetic on the same total for analytic external readers.
        xy[2] = reference
        choice.append(
            policy.decisions(u, text, z["gate"][j], z["q"][j], z["ticket"], xy)
        )
    choices = np.stack(choice)
    old = io.load(data.file(6549, "alternative"), PINS[6549])["choice"]
    for head in (
        "off",
        "noFocus",
        *policy.prior.HEADS[6:26],
        *policy.trust.route.GATES,
    ):
        k = policy.HEADS.index(head)
        np.testing.assert_array_equal(old[:, :, 0, k], choices[:, :, 2, k])
    return {
        "run": 6555,
        "registration": channels.REG,
        "rules": channels.RULES,
        "sources": [
            PINS[i]
            for i in (
                6412,
                6431,
                6432,
                6451,
                6532,
                6536,
                6546,
                6547,
                6548,
                6549,
                6552,
                6553,
                6554,
            )
        ],
        "heads": policy.HEADS,
        "layout": "R6539 layout with three alternative channel representations. Read-only interventions with unchanged response trace. Analytic direct readers use identical arithmetic for unchanged sums.",
    }, {"choice": choices}


if __name__ == "__main__":
    io.save(DEST, *report())
