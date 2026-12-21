"""R6636. Keep the prespecified comparison against unpaired activation."""

import numpy as np
import rtm_repair_span_contrast as compare

intent = compare.intent
score = compare.score
io = compare.io
PINS = compare.PINS
data = compare.data
DEST = data.file(6636, "gain")


def report():
    intent_result = io.load(intent.DEST, PINS[6634])
    a = io.load(compare.DEST, PINS[6635])
    safety = a["loss"][:, :, 0, 0].mean(-1) <= 0.01 + 1.0e-12
    general = a["general"][:, :, :, 0, :, 3].sum(-1) == 0
    checks = np.column_stack(
        (
            intent_result["passed"],
            a["passed"][:, :, 0, :2].all((1, 2, 3)),
            safety.all((1, 2, 3)),
            general.all((1, 2)),
        )
    )
    action = a["rate"][:, :, 0, 0] - a["rate"][:, :, 7, 0]
    loss = a["loss"][:, :, 0, 0] - a["loss"][:, :, 7, 0]
    return {
        "run": 6636,
        "registration": intent.paired.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6634, 6635)],
        "checks": ["applicability", "off", "direct", "fixed", "literal", "general"],
        "layout": "Paired primary minus original mean classifier, by model, seed, condition and population. Positive loss means increased harm.",
    }, {
        "pass": np.array(checks.all()),
        "checks": checks,
        "action": action,
        "loss": loss.mean(-1),
        "general": general,
        "safety": safety,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
