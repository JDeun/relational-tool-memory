"""R6460. Separate shared action repairs from query-dependent decisions."""

import numpy as np
import rtm_repair_odd_score as score

policy = score.policy
io = score.io
PINS = score.PINS
DEST = policy.file(6460, "gap")


def report():
    r = io.load(score.DEST, PINS[6458])
    remaining = r["controls"][..., 1] - r["rate"][:, :, 34]
    first = (r["agree"][:, :, 3] - r["agree"][:, :, 0]) * 0.5
    np.testing.assert_allclose(
        r["rate"][:, :, 34], r["rate"][:, :, 0] + first, atol=1e-12, rtol=0
    )
    better = 0.5 * (r["conflict"][:, :, 0] - r["conflict"][:, :, 3])
    np.testing.assert_allclose(
        better, r["rate"][:, :, 34] - r["rate"][:, :, 3], atol=1e-12, rtol=0
    )
    return {
        "run": 6460,
        "registration": policy.REG,
        "source": PINS[6458],
        "layout": "Mean gain from using the observed common action where both agree, remaining deficit to best external, gain from post over no focus in conflicting cases weighted by their probability. This mixed comparison makes no assumption that either direction is infallible in a shifted population.",
    }, {"agreementGain": first, "remaining": remaining, "focusGain": better}


if __name__ == "__main__":
    io.save(DEST, *report())
