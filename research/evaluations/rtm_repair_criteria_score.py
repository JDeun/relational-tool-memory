"""R6615. Test direct and component gates by model, language and phrasing."""

import numpy as np
import rtm_repair_criteria_policy as policy
import rtm_repair_ordinal_score as old

data = policy.data
io = data.io
PINS = data.PINS
FREEZE = "bf236ad95c55f5a61ba93c0b8e1fb946eb715d0c"
DEST = data.file(6615, "score")


def report():
    z = io.load(data.DEST, PINS[6611])
    u = io.load(policy.DEST, PINS[6614])
    x = u["scores"][:, :, z["restore"]]
    np.testing.assert_array_equal(x >= 0, u["active"][:, :, z["restore"]])
    # Move wording before issue so each group has 24 issues.
    y = old.grade(x.swapaxes(2, 3), z["language"])
    acc = y["rates"][..., 3]
    delta = acc[:, 2:3] - acc[:, [1, 6]]
    result = delta >= np.array([0.05, 0.01])[None, :, None, None] - 1e-12
    return {
        "run": 6615,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[i] for i in (6611, 6614)],
        "rules": policy.RULES,
        "metrics": [
            "priorityOn",
            "literalOn",
            "allFour",
            "accuracy",
            "meanScoreContrast",
        ],
        "layout": "Metrics by model, classifier, original or new wording, English or Korean and metric. Thresholds as in R6609. Delta is middle product minus middle single or text product. Each issue occurs under both wordings.",
    }, {**y, "delta": delta, "advantage": result}


if __name__ == "__main__":
    io.save(DEST, *report())
