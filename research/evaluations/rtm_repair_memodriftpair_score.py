"""R8108. Check all four possible combinations, clustered at the service pair."""

import rtm_repair_memodriftpair_data as p
from rtm_repair_memodriftpair_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "cfd5f5dd8f711bfa8f058b8344995d8091c78d13eb24052de03ee9f6a4971438"
COMMIT = "c209826effc9cf591c234d8353edbd08e63c38a8"
DEST = p.file(8108, "score")


def report():
    if PINS[8107] != LOCK:
        raise ValueError("Predictions must have been frozen")
    d = io.load(p.DEST, PINS[8104])
    y = io.load(p.file(8107, "policy"), LOCK)
    return {
        "run": 8108,
        "registration": p.REG,
        "sources": [PINS[8104], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Counts of fully solved service pairs under four combinations. Separate identical and divergent responses. Paired bootstrap compares the best direct, disabled and output projection variants within each resample.",
    }, evaluate(d["target"], y["amount"], y["restored"])


if __name__ == "__main__":
    io.save(DEST, *report())
