"""R8171. Score entire conditional behaviors on unseen wording families."""

import rtm_repair_memofollow_data as p
from rtm_repair_memofollow_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "ebea1e2873de422fa58662b8f1eb0f361cf63d8d1c3e3f80267f5c1a00effed0"
COMMIT = "bd46946524f30a21d87e17a01c919a2bf788e79b"
DEST = p.file(8171, "score")


def report():
    if PINS[8170] != LOCK:
        raise ValueError("Expected frozen actions")
    d = io.load(p.DEST, PINS[8167])
    h = io.load(p.file(8170, "policy"), LOCK)
    return {
        "run": 8171,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8167], LOCK],
        "layout": "Strict success requires all eight states for a condition. Compare with amount-only, no writes, projection and best direct within each stratified paired draw.",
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
