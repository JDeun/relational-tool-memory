"""R8147. Separate service interpretation from quantity generation."""

import rtm_repair_memointentpair_data as p
from rtm_repair_memointentpair_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "1896e92b53f9c3b73e78cc644e0455200ee5d162ce3717569ddbdd4dd7a0fdd8"
COMMIT = "87a99da71490b9f47853304c824b17a60b69026f"
DEST = p.file(8147, "score")


def report():
    if PINS[8146] != LOCK:
        raise ValueError("Expected locked choices")
    d = io.load(p.DEST, PINS[8143])
    y = io.load(p.file(8146, "policy"), LOCK)
    return {
        "run": 8147,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8143], LOCK],
        "layout": "Teacher access only during scoring by looking up the correctly routed member of the two frozen paths. Joint success requires 16/16. Response to internal corruption compares with each model's own initial output.",
    }, metrics(
        y["amount"],
        d["target"],
        d["keys"],
        d["match"],
        y["selected"],
        y["restored"],
        y["general"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
