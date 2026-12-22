"""R8141. Carry the same inferred changes into every internal and direct choice."""

import rtm_repair_memooriginuse_policy as p
from rtm_repair_memooriginuse_data import env
from rtm_repair_memooriginuse_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "LOCK8140"
COMMIT = "COMMIT8140"
DEST = p.file(8141, "score")


def report():
    if PINS[8140] != LOCK:
        raise ValueError("Expected locked states")
    h = io.load(p.DEST, LOCK)
    target = io.load(p.p.DEST, PINS[8122])["target"]
    changes = env(p.SEED)[-1]
    truth = changes[..., 0] * 2 + changes[..., 1]
    return {
        "run": 8141,
        "registration": p.REG,
        "sources": [PINS[8122], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "8192 state pairs. Both answers correct per display, 16384 presentations per model and register. Paired resampling keeps all trials for a service pair together.",
    }, dict(truth=truth, **metrics(truth, target, h))


if __name__ == "__main__":
    io.save(DEST, *report())
