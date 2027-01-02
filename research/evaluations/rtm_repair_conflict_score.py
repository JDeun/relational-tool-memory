"""R6090. Execute the selected probes and attribute residual mistakes."""

import numpy as np
import rtm_repair_actions as actions
import rtm_repair_conflict_plan as plan

data = plan.data
PINS = plan.PINS
io = plan.io
DEST = data.file(6090, "conflict-score")


def report():
    v = io.load(plan.DEST, PINS[6089])
    for key, value in plan.report()[1].items():
        np.testing.assert_array_equal(value, v[key])
    pairs = data.tools()[12:]
    order = data.schedule()[12:]
    shape = (2, 3, 3, 4, 12, 4)
    fix = np.empty(shape, np.int8)
    receipts = []
    probes = []
    for i, m, r, j, k in np.ndindex(shape[:-1]):
        a, p, s = actions.execute(
            pairs[k], order[k], v["prob"][i, m, r, k], v["buy"][i, m, j, k]
        )
        fix[i, m, r, j, k] = a
        probes.append(p)
        receipts.append(s)
    target = order < 2
    pre = (v["prob"] >= 0.5) == target
    outcome = np.array(receipts).reshape(shape)
    checked = np.array(probes).reshape(shape[:-1])
    exact = outcome == ""
    np.testing.assert_array_equal(exact, (fix == 0) == target)
    correct = exact.sum((-1, -2))
    before = pre.sum((-1, -2))
    bound = before + (~pre).any(-1).sum(-1)
    improved = correct[:, :2, 0, 3] - correct[:, :2, 0, 0]
    candidate = (improved >= 0).all(-1) & (improved > 0).any(-1)
    altered = v["different"]
    useful = (altered & pre[:, :, 0]).sum((-1, -2))
    harmful = (altered & ~pre[:, :, 0]).sum((-1, -2))
    return {
        "run": 6090,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6079, 6089)],
        "readers": plan.READERS,
        "selectors": plan.RULES,
        "layout": "Model, memory state, initial reader, selector, pair, incident. Upper bound uses actual failures only after fixing all choices.",
    }, {
        "fix": fix,
        "receipt": outcome,
        "probe": checked,
        "exact": exact,
        "correct": correct,
        "pre": pre,
        "before": before,
        "bound": bound,
        "useful": useful,
        "harmful": harmful,
        "candidate": candidate,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
