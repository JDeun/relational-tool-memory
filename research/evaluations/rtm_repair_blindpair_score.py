"""R7157. Score the eight-pair replication using the preregistered comparisons."""

import rtm_repair_blindpair_policy as p
from rtm_repair_followon_score import GAPS, evaluate

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7157, "score")
LOCK = "e6dd5912ca61b3259aa9dc3bfd86b625ad0157174b973d196b059f119a2a5453"
COMMIT = "a78c5b6d840e4a02c93a225cf05f66e024d0a9c4"


def report():
    if PINS[7156] != LOCK:
        raise ValueError("Changed prediction set")
    fixed = io.load(p.DEST, LOCK)
    data = io.load(src.DEST, PINS[7153])
    return {
        "run": 7157,
        "registration": src.REG,
        "sources": [PINS[7153], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.METHODS,
        "gaps": GAPS,
        "layout": "R7145 contrasts and leave-one-pair-out comparisons. New operations and inputs.",
    }, evaluate(fixed["choice"], data["index"], fixed["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
