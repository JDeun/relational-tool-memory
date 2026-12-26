"""R6209. Integrate matched decisions over the actual field and probe receipts."""

import numpy as np
import rtm_repair_match_plan as plan

active = plan.active
io = plan.io
PINS = plan.PINS
DEST = plan.plan.base.data.file(6209, "match-risk")


def risk(buy, choice, failed, mass):
    # A purchase always adopts the probe, so its failure mass is common.
    rows = failed[:, 0, None] + choice * (failed[:, 1] - failed[:, 0])[:, None]
    unaided = np.einsum("mnk,rnk->mrk", ~buy, rows)
    paid = np.einsum("mnk,n->mk", buy, failed[:, 2])
    count = np.einsum("mnk,n->mk", buy, mass)
    return np.stack(
        [
            unaided + paid[:, None],
            np.broadcast_to(count[:, None], unaided.shape),
            unaided,
        ],
        -1,
    )


def report():
    x = io.load(plan.DEST, PINS[6208])
    _, s, b = active.kernel.prepare()
    out = {}
    for pre in plan.plan.COHORTS:
        w = s[pre + "_weight"] / 3
        result = np.empty((2, 2, 2, 5, 9, 129, 3))
        for d in (0, 1):
            fail, obs = active.kernel.receipts(pre, b, w[:, ::-1] if d else w)
            for j, i in np.ndindex(2, 2):
                result[d, j, i] = risk(
                    x[pre + "_buy"][j, i], x[pre + "_choice"][j, i], fail, obs[0]
                )
        out[pre + "_risk"] = result
    return {
        "run": 6209,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6208, 6175, 6180)],
        "layout": "Direction, seed, model, inspector, reader, state, then total failure, purchase and unconditional unassisted failure.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
