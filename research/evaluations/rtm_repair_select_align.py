"""R6117. Out-of-sample R6108 gate and distinguishability breakdown."""

import numpy as np
import rtm_repair_select_copies as actions
import rtm_repair_source_score as previous

plan = actions.plan
data = plan.data
PINS = data.PINS
io = plan.io
DEST = data.file(6117, "select-align")


def report():
    a = io.load(data.DEST, PINS[6110])
    raw = io.load(actions.DEST, PINS[6116])
    identical = a["messages"][:, 0] == a["messages"][:, 1]
    acc = previous.by_pair(raw["exact"])
    result = previous.score(raw["exact"][:, :, [0, 4, 3, 2]])
    diff = acc[:, 0, 2, 4] - acc[:, 0, 1, 4]
    gain, se = previous.summary(diff)
    passed = result["candidate"] & (gain >= 0.05) & (gain > 2 * se)
    grouped = np.stack(
        [acc[..., group].mean(-1) for group in (identical, ~identical)], -1
    )
    return {
        "run": 6117,
        "registration": data.REG,
        "sources": [PINS[6110], PINS[6116]],
        "policies": actions.POLICIES,
        "worlds": plan.WORLDS,
        "passed": bool(passed.all()),
        "unique": bool(result["unique"].all()),
        "layout": "Accuracy per model, reader, policy, world, pair. Last axis of grouped is indistinguishable/distinct histories. Full R6108 criteria applied across all 12 pairs.",
    }, {
        **result,
        "accuracy": acc,
        "grouped": grouped,
        "identical": identical,
        "extraGain": gain,
        "extraSE": se,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
