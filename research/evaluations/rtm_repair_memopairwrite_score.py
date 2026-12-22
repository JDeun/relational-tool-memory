"""R8126. Grade the common 16-presentation criterion per service pair."""

import rtm_repair_memopairwrite_data as p
from rtm_repair_memopairwrite_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "LOCK8125"
COMMIT = "COMMIT8125"
DEST = p.file(8126, "score")


def report():
    if PINS[8125] != LOCK:
        raise ValueError("Expected locked prediction grid")
    d = io.load(p.DEST, PINS[8122])
    y = io.load(p.file(8125, "policy"), LOCK)
    return {
        "run": 8126,
        "registration": p.REG,
        "sources": [PINS[8122], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Per-service perfection and row-level quantity accuracy. Primary hard requests. Both languages resampled separately, direct winner reselected per draw. Flip arm also scored against flipped targets.",
    }, metrics(y["amount"], d["target"], d["keys"], y["restored"], y["general"])


if __name__ == "__main__":
    io.save(DEST, *report())
