"""R6227. Conditional repairs and actual probe receipts for fresh tool pairs."""

import numpy as np
import rtm_repair_fresh_policy as policy
import rtm_repair_triplet_score as law

data = policy.data
io = data.io
PINS = data.PINS
DEST = data.file(6227, "fresh-actions")


def calls():
    probe = np.zeros((3, 2), bool)
    success = np.zeros((3, 2, 2), bool)
    logs = []
    for j in range(3):
        for fault in (0, 1):
            probed, msg = data.held.run(j, bool(fault), True)
            probe[j, fault] = probed
            logs.append(msg)
            for side in (0, 1):
                ok, text = data.held.run(j, bool(fault), bool(side))
                success[j, fault, side] = ok
                logs.append(text)
                if ok != (fault == side) or ok != (text == ""):
                    raise ValueError("Wrong field intervention")
    np.testing.assert_array_equal(probe, np.tile([False, True], (3, 1)))
    return probe, success, np.asarray(logs)


def report():
    a = io.load(data.DEST, PINS[6223])
    io.load(policy.DEST, PINS[6226])
    probe, success, text = calls()
    out = {**data.designs(), "probe": probe, "success": success, "text": text}
    for n, pre in enumerate(data.COHORTS, 2):
        out[pre + "_w"] = law.weights(a, pre, n)
        out[pre + "_tool"] = a[pre + "_pair"] - 3
    return {
        "run": 6227,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6223, 6226)],
        "layout": "One actual probe per tool and fault, one repair per tool, fault and field. Receipt texts in probe, fix-second, fix-first order. Conditional probabilities over observation, fault and independent report flip for each tool. World and inspection axes scenario, cycle and tool.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
