"""R6108. Matched inspection and equal-world scores for link synchronization."""

import rtm_repair_align_actions as actions
import rtm_repair_source_score as previous

plan = actions.plan
fresh = plan.fresh
PINS = plan.PINS
io = plan.io
DEST = fresh.file(6108, "align-score")


def report():
    raw = io.load(actions.DEST, PINS[6107])
    # The R6103 gate reads item, all and candidate at indices 0, 1 and 3.
    old = io.load(previous.actions.DEST, PINS[6102])
    folded = raw["exact"][:, :, [0, 1, 3, 2]].copy()
    folded[:, 0, 1] = old["exact"][:, 0, 1]
    result = previous.score(folded)
    acc = previous.by_pair(raw["exact"])
    impact = acc[:, 0, 2, 4] - acc[:, 0, 1, 4]
    gain, se = previous.summary(impact)
    passed = result["candidate"] & (gain >= 0.05) & (gain > 2 * se)
    return {
        "run": 6108,
        "registration": plan.REG,
        "sources": [PINS[6102], PINS[6107]],
        "policies": actions.POLICIES,
        "worlds": plan.previous.WORLDS,
        "passed": bool(passed.all()),
        "unique": bool(result["unique"].all()),
        "layout": "Post-hoc transfer sample replay. Candidate is original gate, passed also requires incremental gain in the mixed common source. Accuracy in native policy order.",
    }, {**result, "accuracy": acc, "extraGain": gain, "extraSE": se, "passed": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
