"""R6651. Apply the registration separately to screening and adoption."""

import json

import numpy as np
import rtm_repair_guard_score as score
import rtm_repair_span_accuracy as accuracy

data = score.data
PINS = data.PINS
io = data.io
DEST = data.file(6651, "decision")


def decide(u, intent):
    core = u["screen"][:, :, 0, :2]
    action = u["passed"][:, :, 0, :2]
    preserve = u["lost"][:, :, 0, score.MAIN] <= 0.01 + 1.0e-12
    ordinary = ~u["ordinary"][:, :, :, 0, :, 3].any((1, 2, 3))
    screen = core.all((1, 2, 3, 4))
    adopt = np.column_stack(
        [action.all((1, 2, 3)), preserve.all((1, 2, 3)), ordinary, intent["passed"]]
    )
    return {
        "advance": screen,
        "candidate": np.array(screen.all()),
        "eligibility": adopt,
        "eligible": np.array(adopt.all()),
        "screenCells": core.sum((1, 2, 3)),
        "jointCells": core.all(-1).sum((1, 2, 3)),
        "adoptCells": action.sum((1, 2, 3)),
        "literalCells": preserve.sum((1, 2, 3)),
    }


def report():
    a = io.load(score.DEST, PINS[6648])
    z = io.load(accuracy.DEST, PINS[6623])
    verify = io.load(data.file(6649, "verify"), PINS[6649])
    if verify["mismatch"].any() or max(v.max() for v in verify.values()) > 1.0e-12:
        raise ArithmeticError("Verification failed")
    io.load(data.file(6650, "paths"), PINS[6650])
    cost = []
    for j, name in enumerate(data.MODELS):
        meta = json.loads(data.file(6645 + j, "apply-" + name).read_text())
        c = meta["cost"]
        cost.append(
            [
                c[k]
                for k in (
                    "internalParams",
                    "externalParams",
                    "internalMAC",
                    "tanhMAC",
                    "linearMAC",
                )
            ]
        )
    return {
        "run": 6651,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[k] for k in (6623, 6645, 6646, 6648, 6649, 6650)],
        "checks": ["off", "direct", "fixed", "literal", "general", "intent"],
        "layout": "Two screening counts plus conjunction out of 8 per model. Three action thresholds out of 8, literal preservation out of 16. Costs give matrix and tanh parameters, internal, tanh and linear MACs per request after shared features. Screening is not fresh confirmation.",
    }, {"cost": np.array(cost), **decide(a, z)}


if __name__ == "__main__":
    io.save(DEST, *report())
