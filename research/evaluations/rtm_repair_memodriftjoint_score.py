"""R8120. Grade constrained readouts under a changed transition and error law."""

import rtm_repair_memodriftjoint_policy as p
from rtm_repair_memodriftjoint_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "9849e3d291345b5c2e5eb1822d89f7b9610a9ea0474766cc0526a0ccf241fdcb"
COMMIT = "91fcbcc751b837e5e129e2e2de9f26edebebdaeb"
DEST = p.file(8120, "score")


def report():
    if PINS[8119] != LOCK:
        raise ValueError("Frozen table and audit choices required")
    h = io.load(p.DEST, LOCK)
    d = io.load(p.source.DEST, PINS[8104])
    _, truth, regime, noise = p.env()
    result = evaluate(d["target"], truth, h["paths"], h["table"])
    return {
        "run": 8120,
        "registration": p.REG,
        "sources": [PINS[8104], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Development counts from all four known combinations. Confirmatory endpoint uses active after-query decisions on new histories with mismatched rates.",
    }, dict(truth=truth, regime=regime, noise=noise, **result)


if __name__ == "__main__":
    io.save(DEST, *report())
