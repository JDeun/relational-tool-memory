"""R6603. Verify frozen matrix and external read sizes, including activation overhead."""

import json

import numpy as np
import rtm_repair_replica_score as score
import rtm_repair_tied_budget as old

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6603, "budget")


def report():
    y = io.load(score.DEST, PINS[6596])
    trace = io.load(policy.trust.DEST, PINS[6591])
    gate = io.load(policy.gate.DEST, PINS[6594])
    prev = io.load(old.DEST, PINS[6577])
    rows = []
    for j, name in enumerate(policy.MODELS):
        f = score.data.file(6592 + j, "apply-" + name)
        meta = json.loads(f.read_text())
        u = io.load(f, PINS[6592 + j])
        w = io.load(old.score.data.file(6568 + j, "apply-" + name), PINS[6568 + j])
        costs = []
        elapsed = []
        for i, label in enumerate(policy.ARMS):
            arm = policy.arm(u, label)
            np.testing.assert_array_equal(arm["matrix"], w[label + "_matrix"])
            np.testing.assert_array_equal(
                y["counts"][j, i], [x.size for x in arm["matrix"]]
            )
            costs.append([meta["cost"][label][k] for k in old.FIELDS])
            elapsed.append(
                [[r[k] for k in old.TIMES[1:]] for r in meta["details"][label]]
            )
        np.testing.assert_array_equal(costs, prev["cost"][j, [0, 2, 3]])
        gate_size = np.array(
            [
                [len(gate[name + "_" + k + suffix]) for suffix in ("_coef", "_mean")]
                for k in policy.gate.NAMES[:4]
            ]
        )
        rows.append({"cost": costs, "time": elapsed, "gateSize": gate_size})
    paid = (trace["selected"] >= 0).sum(-1)
    if not np.all(paid == 360):
        raise ValueError("Inspection budget")
    return {
        "run": 6603,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6568, 6569, 6577, 6591, 6592, 6593, 6594, 6596)],
        "fields": old.FIELDS,
        "times": old.TIMES[1:],
        "layout": "Per model, write and optional seed. Compare R6577 tensor counts exactly. Gate coefficient including intercept and feature mean sizes are separate. The gate needs one additional pre-option encoding per distinct prompt. Cached timing excludes common preparation and gate, and does not measure a deployed end-to-end system.",
    }, {"paid": paid, **{k: np.stack([r[k] for r in rows]) for k in rows[0]}}


if __name__ == "__main__":
    io.save(DEST, *report())
