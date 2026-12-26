"""R6100. Reproduce the R6085 interventions and R6090 inspection crossing."""

import numpy as np
import rtm_repair_actions as actions
import rtm_repair_source_plan as plan

fresh = plan.fresh
io = plan.io
PINS = plan.PINS
DEST = fresh.file(6100, "fresh-actions")


def run(prob, buy, tools, order):
    if buy.shape != prob.shape or prob.shape[-2:] != (12, 4):
        raise ValueError("Expected twelve four-case groups")
    fix = np.empty(prob.shape, np.int8)
    probes = []
    receipts = []
    for idx in np.ndindex(fix.shape[:-1]):
        k = idx[-1]
        choice, check, raw = actions.execute(tools[k], order[k], prob[idx], buy[idx])
        fix[idx] = choice
        probes.append(check)
        receipts.extend(raw)
    outcome = np.array(receipts).reshape(fix.shape)
    return {
        "fix": fix,
        "receipt": outcome,
        "probe": np.array(probes).reshape(fix.shape[:-1]),
        "exact": outcome == "",
    }


def report():
    v = io.load(plan.DEST, PINS[6099])
    for key, val in plan.report()[1].items():
        np.testing.assert_array_equal(v[key], val)
    tools = fresh.tools()
    order = fresh.schedule()
    plain = run(v["prob"], v["buy"], tools, order)
    p, b = np.broadcast_arrays(
        v["conflict_prob"][:, :, :, None], v["conflict_buy"][:, :, None]
    )
    crossed = run(p, b, tools, order)
    return {
        "run": 6100,
        "registration": fresh.REG,
        "sources": [PINS[6096], PINS[6099]],
        "arms": plan.ARMS,
        "layout": "Eight reader replication, then re-pair three initial scores with four inspection rules. Receipt is empty only on successful execution.",
    }, {**plain, **{"conflict_" + k: a for k, a in crossed.items()}}


if __name__ == "__main__":
    io.save(DEST, *report())
