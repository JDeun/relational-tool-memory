"""R6604. Verify write limits, exact correction, live checks and inactive prompts."""

import json

import numpy as np
import rtm_repair_ordered_restore as prior
import rtm_repair_replica_policy as policy
import rtm_repair_tied_policy as legacy

io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6604, "restore")


def report():
    rows = []
    for j, name in enumerate(policy.MODELS):
        path = policy.data.file(6592 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        u = io.load(path, PINS[6592 + j])
        ref = io.load(legacy.data.file(6568 + j, "apply-" + name), PINS[6568 + j])
        for key in policy.ARMS:
            np.testing.assert_array_equal(u[key + "_matrix"], ref[key + "_matrix"])
        checks = []
        for label in policy.ARMS:
            arm = policy.arm(u, label)
            check = prior.audit(meta["details"][label], arm)
            lost = arm["ordinary_lostCount"]
            if lost[:, 1].any():
                raise ValueError("Inactive accuracy changed")
            checks.append({**check, "lost": lost})
        rows.append({k: np.stack([r[k] for r in checks]) for k in checks[0]})
    return {
        "run": 6604,
        "registration": policy.data.REG,
        "sources": [PINS[n] for n in (6568, 6569, 6592, 6593)],
        "arms": policy.ARMS,
        "layout": "R6455 checks by model, write and seed. Frozen matrices checked against R6568/69. Forced activation is a stress control. R6592/93 require exact hidden and logit restoration before saving.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
