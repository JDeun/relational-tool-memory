"""R7245. Verify both witnesses without repeating the optimization."""

import numpy as np
import rtm_repair_routelimit_score as s
from rtm_repair_routelimit_check import audit
from rtm_repair_stopaudit_verify import compare

io, PINS, p = s.io, s.PINS, s.p
DEST = p.file(7245, "verify")


def verify(args, result):
    check = audit(*args, result["actions"], result["opponents"])
    compare({k: result[k] for k in check}, check)
    status = np.array(
        [
            1 if a >= 0.01 else -1 if b + 1e-12 < 0.01 else 0
            for a, b in zip(check["lower"], check["upper"], strict=True)
        ],
        np.int8,
    )
    if not np.array_equal(status, result["status"]):
        raise ValueError("Different feasibility conclusion")
    return {**check, "status": status}


def report():
    result = io.load(s.DEST, PINS[7244])
    return {
        "run": 7245,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7225, 7231, 7244)],
        "layout": "Feasibility of the two mixtures and independently evaluated one-sided bounds on the same 128 questions.",
    }, verify(p.inputs(), result)


if __name__ == "__main__":
    io.save(DEST, *report())
