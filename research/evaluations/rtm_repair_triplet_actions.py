"""R6174. Execute held repairs and pay for actual checks only after decisions."""

import numpy as np
import rtm_repair_bridge_execute as runner
import rtm_repair_triplet_policy as policy

PINS = policy.PINS
io = policy.io
data = policy.data
DEST = data.file(6174, "triplet-actions")


def report():
    a = io.load(data.DEST, PINS[6170])
    p = io.load(policy.DEST, PINS[6173])
    out = {}
    for pre in policy.COHORTS:
        rows = [
            runner.execute(a[pre + "_pair"] - 3, f, b, run=data.held.run)
            for f, b in zip(p[pre + "_first"], p[pre + "_buy"], strict=True)
        ]
        out.update({pre + "_" + k: np.stack([r[k] for r in rows]) for k in rows[0]})
    return {
        "run": 6174,
        "registration": data.REG,
        "sources": [PINS[6170], PINS[6173]],
        "layout": "Two and three path prefixes. Seed, backbone, arm, history, first-field fault, verifier flip. Zero seen and probe index -1 mean no purchase. Text dictionary is per seed and cohort.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
