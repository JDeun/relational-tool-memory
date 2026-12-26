"""R6660. Apply a new order judgment to the frozen response bank."""

import numpy as np
import rtm_repair_guard_score as old
import rtm_repair_orderprobe_accuracy as acc

data = acc.data
io = data.io
PINS = data.PINS
DEST = data.file(6660, "replay")


def report():
    u = io.load(old.policy.DEST, PINS[6647])
    ids = io.load(old.policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(old.policy.prior.CONDITIONS)
    ]
    x = io.load(acc.gate.DEST, PINS[6658])
    active = np.zeros((2, 8, 120), bool)
    active[:, list(old.policy.GATES), :96] = x["mask"]
    edge = io.load(old.old.old.DEST, PINS[6596])["edge"][
        list(old.policy.prior.CONDITIONS)
    ]
    target = io.load(old.prior.previous.DEST, PINS[6598])["literalGold"][:, 0]
    result = old.score(u["choice"], u["null"], active, ids, edge, target)
    ratios = old.compare(result["path"], result["loss"])
    before = io.load(old.DEST, PINS[6648])
    delta = ratios["rate"] - before["rate"][:, :, 0:1]
    reduction = before["lost"][:, :, 0:1] - ratios["lost"]
    return {
        "run": 6660,
        "registration": data.REG,
        "freeze": acc.FREEZE,
        "sources": [PINS[k] for k in (6591, 6596, 6598, 6647, 6648, 6658)],
        "layout": "Original R6619 role-specific responses. Only the external activation mask changes. Method axis in order centered, raw, character. The continuous feature within each write remains unchanged. Fresh instructions do not contribute to this replay.",
    }, {
        **result,
        **ratios,
        "vsAction": delta,
        "vsLoss": reduction,
        "ordinaryUpper": x["task"][:, 96:].sum(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
