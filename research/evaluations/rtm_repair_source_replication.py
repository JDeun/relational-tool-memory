"""R6101. Confirm the prior error-localization and one-probe hypotheses on new pairs."""

import numpy as np
import rtm_repair_score as previous
import rtm_repair_source_baseline as actions

plan = actions.plan
fresh = plan.fresh
PINS = plan.PINS
io = plan.io
DEST = fresh.file(6101, "fresh-score")


def crossed(v, raw, target):
    pre = (v["conflict_prob"] >= 0.5) == target
    exact = raw["conflict_exact"]
    np.testing.assert_array_equal(
        exact, pre[:, :, :, None] | v["conflict_buy"][:, :, None]
    )
    correct = exact.sum((-2, -1))
    before = pre.sum((-2, -1))
    limit = before + (~pre).any(-1).sum(-1)
    changes = correct[:, :2, 0, 3] - correct[:, :2, 0, 0]
    return {
        "crossed": correct,
        "initial": before,
        "ceiling": limit,
        "conflictGate": (changes.min(-1) >= 0) & (changes.max(-1) > 0),
    }


def report():
    v = io.load(plan.DEST, PINS[6099])
    raw = io.load(actions.DEST, PINS[6100])
    order = fresh.schedule()
    target = order < 2
    far = order % 2 == 1
    values = previous.evaluate(v, raw, target, far)
    cross = crossed(v, raw, target)
    return {
        "run": 6101,
        "registration": fresh.REG,
        "sources": [PINS[6099], PINS[6100]],
        "arms": plan.ARMS,
        "selectors": plan.prior.conflict.RULES,
        "readers": plan.prior.conflict.READERS,
        "layout": "Original clean R6086 criteria and R6090 conflict candidate, without new training or slope fitting.",
        **{k: bool(values[k].all()) for k in ("improved", "unique")},
        "conflictGate": bool(cross["conflictGate"].all()),
    }, {"target": target, "far": far, **values, **cross}


if __name__ == "__main__":
    io.save(DEST, *report())
