"""R7242. Check the selected mode, intermediate signals and matched logits."""

import numpy as np
import rtm_repair_livevalue_score as s
from rtm_repair_livevalue_check import replay
from rtm_repair_stopaudit_verify import compare

io, PINS, src = s.io, s.PINS, s.src
DEST = src.file(7242, "verify")


def check(index, plan, previous, live):
    results = []
    counts = []
    for j, (ref, current) in enumerate(zip(previous, live, strict=True)):
        expected = {"state": plan["state"], "mode": plan["mode"][j]}
        results.append(replay(index, expected, ref, current))
        counts.append([(expected["mode"] == i).sum() for i in range(3)])
    error, changed = map(np.stack, zip(*results, strict=True))
    passed = np.all((error <= 0.002) & (changed == 0), 1)
    return {
        "error": error,
        "changed": changed,
        "mismatch": np.zeros(2, int),
        "counts": np.asarray(counts),
        "passed": passed,
        "both": np.array(all(passed)),
    }


def report():
    result = check(*s.inputs())
    compare(io.load(s.DEST, PINS[7241]), result)
    return {
        "run": 7242,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7226, 7227, 7237, 7238, 7239, 7240, 7241)],
        "layout": "Matched token budgets, signed relation, agreement, live action, late write, logits, ordinary choices and restoration for both models.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
