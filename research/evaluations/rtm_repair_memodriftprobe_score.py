"""R8111. Score decisions after the audit plans and model readers are frozen."""

import rtm_repair_memodriftprobe_policy as p
from rtm_repair_memodriftprobe_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "ccf1925c0c42f22c09463b56581edeb0ed8b95e9afc43d69bde466f55a94bd9c"
COMMIT = "c209826effc9cf591c234d8353edbd08e63c38a8"
DEST = p.file(8111, "score")


def report():
    if PINS[8110] != LOCK:
        raise ValueError("Audit decisions changed")
    d = io.load(p.source.DEST, PINS[8104])
    y = io.load(p.source.file(8107, "policy"), PINS[8107])
    h = io.load(p.DEST, LOCK)
    _, truth, regime, noise = p.generate()
    result = evaluate(d["target"], truth, y, h)
    return {
        "run": 8111,
        "registration": p.REG,
        "sources": [PINS[8104], PINS[8107], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "A step requires both requested quantities. Report provider-clustered results and paired differences against latest, prior, alternating, best direct, best off and best projection.",
    }, dict(truth=truth, regime=regime, noise=noise, **result)


if __name__ == "__main__":
    io.save(DEST, *report())
