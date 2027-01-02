"""R6632. Registered decision, including both kinds of preservation tests."""

import numpy as np
import rtm_repair_span_accuracy as acc
import rtm_repair_span_protect as protect
import rtm_repair_span_score as score

io = score.io
data = score.data
PINS = score.PINS
DEST = data.file(6632, "decision")


def decide(accuracy, action, harm):
    safety = harm["safe"][:, :, 0].all((1, 2, 3))
    general = harm["noLoss"][:, :, :, 0].all((1, 2))
    goals = action["passed"][:, :, 0, :2].all((1, 2, 3))
    checks = np.column_stack((accuracy["passed"], goals, safety, general))
    return {
        "checks": checks,
        "pass": np.array(checks.all()),
        "cell": action["passed"][:, :, 0, :2].sum((1, 2, 3)),
    }


def report():
    accuracy = io.load(acc.DEST, PINS[6623])
    action = io.load(score.DEST, PINS[6628])
    harm = io.load(protect.DEST, PINS[6629])
    for n, label in [(6630, "verify"), (6631, "paths")]:
        io.load(data.file(n, label), PINS[n])
    return {
        "run": 6632,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6623, 6628, 6629, 6630, 6631)],
        "checks": [
            "applicability",
            "off",
            "bestDirect",
            "bestFixed",
            "literal",
            "general",
        ],
        "layout": "All six requirements on each model. Action counts by model and three comparators out of eight. Literal bound per cell over four conditions, general stress requires no lost answers across seeds and both vector sources.",
    }, decide(accuracy, action, harm)


if __name__ == "__main__":
    io.save(DEST, *report())
