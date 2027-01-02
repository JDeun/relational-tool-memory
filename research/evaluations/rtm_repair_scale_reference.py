"""R6205. Replay coarse internal writes and initial twelve-check controls."""

import numpy as np
import rtm_repair_scale_fixed as fixed
import rtm_repair_scale_online as active
import rtm_repair_switch_fixed as old

plan = active.plan
io = plan.io
PINS = plan.PINS
DEST = plan.base.data.file(6205, "scale-reference")


def report():
    a = io.load(plan.DEST, PINS[6200])
    t = io.load(plan.prior.DEST, PINS[6181])
    z = io.load(active.kernel.DEST, PINS[6194])
    prev = io.load(active.online.DEST, PINS[6195])
    old_fixed = io.load(old.DEST, PINS[6197])
    p, s, b = active.kernel.prepare()
    world = a["world"].reshape(-1, 128)
    out = {}
    for pre in plan.COHORTS:
        coarse = z[pre + "_kernel"][:, :, :, :1]
        risk = z[pre + "_reward"][:, :, :, :1]
        y, _, _ = active.online.paths(coarse, risk, p["grid"], world)
        np.testing.assert_allclose(
            y[:6], prev[pre + "_metrics"][..., :1, :], atol=2e-11, rtol=0
        )
        values = old.fixed(pre, {**p, "schedule": world}, s, b, t)
        match = np.stack([t[pre + str(r) + "match"][:, :, 0] for r in (0, 1)])
        # The paid suffix distributions are exactly the per-state coarse risks.
        if risk.min() < -1e-12 or risk.max() > 1 + 1e-12:
            raise ValueError("Invalid failure or purchase rates")
        ref = fixed.baseline(world, match, risk[:, :, :, 0].clip(0, 1))
        np.testing.assert_allclose(values[..., 0, :3], ref, atol=2e-11, rtol=0)
        np.testing.assert_allclose(
            values[:6], old_fixed[pre + "_metrics"], atol=2e-11, rtol=0
        )
        out[pre + "_metrics"] = np.concatenate((y, values), axis=-2)
    return {
        "run": 6205,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6200, 6181, 6194, 6195, 6197, 6193, 6175, 6180)],
        "arms": ["coarse", "fixed"],
        "metrics": active.online.METRICS,
        "layout": "Same paths and layout as R6204. Coarse is the R6195 internal mixture. Fixed is the R6197 initial summary.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
