"""R6578. Verify write limits, exact correction, live checks and inactive prompts."""

import json

import numpy as np
import rtm_repair_equivariant_policy as legacy
import rtm_repair_ordered_restore as prior
import rtm_repair_tied_policy as policy

io = policy.io
PINS = policy.PINS
DEST = policy.data.file(6578, "general")


def report():
    rows = []
    for j, name in enumerate(policy.MODELS):
        path = policy.data.file(6568 + j, "apply-" + name)
        meta = json.loads(path.read_text())
        u = io.load(path, PINS[6568 + j])
        ref = io.load(legacy.data.file(6517 + j, "apply-" + name), PINS[6517 + j])
        for k, x in policy.arm(u, "separate").items():
            if k.startswith(("ext0_", "ext1_")) or k == "matrix":
                np.testing.assert_array_equal(x, ref["joint_" + k])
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
        "run": 6578,
        "registration": policy.data.REG,
        "sources": [PINS[n] for n in (6517, 6518, 6568, 6569)],
        "arms": policy.ARMS,
        "layout": "R6455 checks by model, write and seed. Both external heads and projection verified against R6517/18 for separate. Forced activation is a stress control. R6568/69 require exact hidden and logit restoration before saving.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
