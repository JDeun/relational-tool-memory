"""R7121. Apply the exact R7112 contrasts to the eight new pairs."""

import rtm_repair_farbank_policy as p
import rtm_repair_reliant_score as original

src = p.src
io, PINS = p.io, p.PINS
DEST = src.file(7121, "score")
LOCK = "6eeb159177a85b5da05a289e1008d11ec8148b13a241e06c53407a9d69f9bce1"
COMMIT = "d4d2531bd77fc1110de4620a5d327f723a5b508d"


def report():
    if PINS[7120] != LOCK:
        raise ValueError("Predictions differ from the published freeze")
    data = io.load(src.DEST, PINS[7117])
    fixed = io.load(p.DEST, LOCK)
    return {
        "run": 7121,
        "registration": src.REG,
        "sources": [PINS[7117], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.METHODS,
        "damaged": p.DAMAGED,
        "gaps": original.GAPS,
        "thresholds": original.MINIMUM.tolist(),
        "layout": "R7112 contrasts, language and leave-one-pair-out breakdowns on the new tool panel. The two additional corrupt singletons are reserved for the follow-up inspection study.",
    }, original.evaluate(
        fixed["choice"], fixed["damaged"], data["index"], fixed["passed"]
    )


if __name__ == "__main__":
    io.save(DEST, *report())
