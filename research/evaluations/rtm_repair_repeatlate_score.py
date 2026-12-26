"""R7205. Apply the original margins to a held-out transfer of d+ed."""

import rtm_repair_repeatlate_policy as p
from rtm_repair_latepair_score import GAPS, evaluate

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7205, "score")
LOCK = "84547f3b7c2ecd764a36d0195f4e878ccaad793cacbc1afefae43b2bc479a1b3"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"


def report():
    if PINS[7204] != LOCK:
        raise ValueError("Choices changed")
    f = io.load(p.DEST, LOCK)
    index = io.load(src.DEST, PINS[7201])["index"]
    return {
        "run": 7205,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7201, 7204)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "gaps0": (*GAPS, "off"),
        "gaps46": (*GAPS, "originalFusion", "off"),
        "layout": "Clean proportions. Reselect the best direct control for each omitted tool. Candidate ids refer to the bank following the first 50 methods.",
    }, evaluate(f["choice"], index, f["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
