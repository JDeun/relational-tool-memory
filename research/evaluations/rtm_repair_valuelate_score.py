"""R7229. Apply the original margins to a held-out transfer of d+ed."""

import rtm_repair_valuelate_policy as p
from rtm_repair_latepair_score import GAPS, evaluate

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7229, "score")
LOCK = "LOCK7228"
COMMIT = "COMMIT7228"


def report():
    if PINS[7228] != LOCK:
        raise ValueError("Choices changed")
    f = io.load(p.DEST, LOCK)
    index = io.load(src.DEST, PINS[7225])["index"]
    return {
        "run": 7229,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7225, 7228)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "gaps0": (*GAPS, "off"),
        "gaps46": (*GAPS, "originalFusion", "off"),
        "layout": "Clean proportions. Reselect the best direct control for each omitted tool. Candidate ids refer to the bank following the first 50 methods.",
    }, evaluate(f["choice"], index, f["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
