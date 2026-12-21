"""R7212. Replay the new budget decision tree and all comparisons."""

import numpy as np
import rtm_repair_repeatstop_score as score
from rtm_repair_stopaudit_verify import compare, confirm, rebuild, totals

p, src, io, PINS = score.p, score.src, score.io, score.PINS
DEST = p.file(7212, "verify")


def report():
    f = io.load(src.DEST, PINS[7207])
    estimate = io.load(p.old.cal.DEST, PINS[7159])["estimate"][1]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    index = io.load(src.panel.src.DEST, PINS[7201])["index"]
    prior = io.load(src.file(7208, "score"), PINS[7208])
    passed = io.load(src.file(7209, "verify"), PINS[7209])["passed"]
    frozen = io.load(p.DEST, PINS[7210])
    result = io.load(score.DEST, PINS[7211])
    calls, state = rebuild(f["q"], estimate)
    if not np.array_equal(calls, frozen["calls"]) or not np.array_equal(
        state, frozen["state"]
    ):
        raise ValueError("Changed stopping or correction decision")
    counts = totals(calls, state, f["bank"], mass, index)
    compare(result, confirm(counts, prior, passed))
    return {
        "run": 7212,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7159, 7160, 7201, 7207, 7208, 7209, 7210, 7211)],
        "layout": "Checks every stopping action, independently integrated choices and each two-point mixture at the same mean budget.",
    }, {
        "matched": np.array([calls.size, state.size, counts["mean"].size]),
        "accept": result["accept"],
        "both": result["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
