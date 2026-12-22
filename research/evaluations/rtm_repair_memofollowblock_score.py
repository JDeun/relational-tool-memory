"""R8186. Score entire conditional behaviors on unseen wording families."""

import rtm_repair_memofollowblock_data as p
from rtm_repair_memofollowblock_metrics import metrics
from rtm_repair_memofollowprobe_policy import DEST as CHECK_PATH

io, PINS = p.io, p.PINS
LOCK = "LOCK8185"
COMMIT = "COMMIT8185"
CHECK_LOCK = "CHECK8188"
DEST = p.file(8186, "score")


def report():
    if PINS[8185] != LOCK:
        raise ValueError("Expected frozen actions")
    if PINS.get(8188) != CHECK_LOCK:
        raise ValueError("Expected frozen check selection")
    io.load(CHECK_PATH, CHECK_LOCK)
    h = io.load(p.file(8185, "policy"), LOCK)
    d = io.load(p.DEST, PINS[8182])
    return {
        "run": 8186,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8182], LOCK, CHECK_LOCK],
        "layout": "Single-service comparison over 64 full profiles. Separate weight reuse and retrieval, retain all-condition and intervention diagnostics.",
    }, metrics(
        h["actions"],
        d["target"],
        d["group"][128:],
        d["kind"][128:],
        h["restored"],
        h["general"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())
