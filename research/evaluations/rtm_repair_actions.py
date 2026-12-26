"""R6085. Execute one chosen intervention per pair and the resulting repairs."""

import numpy as np
import rtm_repair_plan as plan

io = plan.io
data = plan.data
PINS = plan.PINS
DEST = data.file(6085, "actions")


def execute(pair, order, forecast, buy):
    # Present the classifier's chosen field to the environment. Only the
    # selected intervention's success bit can override the classifier.
    fix = (forecast < 0.5).astype(int)
    if buy.sum() != 1:
        raise ValueError("One inspection per pair")
    idx = int(buy.argmax())
    code = int(order[idx])
    probe = data.observe(pair, code // 2, 4 + code % 2, 0)
    fix[idx] = int(bool(probe))
    receipts = []
    for i, code in enumerate(order):
        receipt = data.observe(pair, int(code) // 2, 2 + int(code) % 2, int(fix[i]))
        receipts.append(receipt)
    return fix, probe, receipts


def report():
    v = io.load(plan.DEST, PINS[6084])
    for name, t in plan.report()[1].items():
        np.testing.assert_array_equal(t, v[name])
    pairs = data.tools()[12:]
    order = data.schedule()[12:]
    fix = np.empty_like(v["prob"], dtype=np.int8)
    checks = []
    receipts = []
    for i, j, k in np.ndindex(fix.shape[:3]):
        chosen, probe, raw = execute(
            pairs[k], order[k], v["prob"][i, j, k], v["buy"][i, j, k]
        )
        fix[i, j, k] = chosen
        checks.append(probe)
        receipts.append(raw)
    actual = np.asarray(receipts).reshape(fix.shape)
    probes = np.asarray(checks).reshape(fix.shape[:3])
    return {
        "run": 6085,
        "registration": data.REG,
        "sources": [PINS[6079], PINS[6084]],
        "arms": plan.ARMS,
        "probes": len(probes.ravel()),
        "requests": int(fix.size),
        "layout": "Probe targets the first field of a separate input. Empty receipt means both operations completed. Fix stores the actual field 0 or 1.",
    }, {"fix": fix, "probe": probes, "receipt": actual, "exact": actual == ""}


if __name__ == "__main__":
    io.save(DEST, *report())
