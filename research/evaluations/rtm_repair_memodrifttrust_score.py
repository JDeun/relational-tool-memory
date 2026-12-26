"""R8117. Distinguish trusting a channel from updating its interpretation."""

import rtm_repair_memodrifttrust_policy as p
from rtm_repair_memodrifttrust_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "47b2ec78f1c672043013c941bfa5df85c6f786fc5dd5de67ae168a6561a12a5a"
COMMIT = "a467d03672fa125b7ddd98eec9710d74a9f74f8a"
DEST = p.file(8117, "score")


def report():
    if PINS[8116] != LOCK:
        raise ValueError("Expected frozen state sequences")
    h = io.load(p.DEST, LOCK)
    y = io.load(p.source.file(8107, "policy"), PINS[8107])
    d = io.load(p.source.DEST, PINS[8104])
    _, truth, reverse, _, noise = p.generate()
    result = evaluate(d["target"], y["amount"], truth, reverse, h)
    return {
        "run": 8117,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8104], PINS[8107], LOCK],
        "layout": "Both services correct, before any same-step archival review. State and action contrasts are preregistered only on the midstream switch panel.",
    }, dict(truth=truth, reverse=reverse, noise=noise, **result)


if __name__ == "__main__":
    io.save(DEST, *report())
