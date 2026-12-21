"""R7208. Compare measured responses under repeated inspection errors."""

import rtm_repair_repeattrust_policy as p
from rtm_repair_latetrust_score import clean, evaluate

io, PINS = p.io, p.PINS
DEST = p.file(7208, "score")
LOCK = "29e231fd4f6778bc7beb690a3e237553acb748364b7283c4944ae9f54041dc2b"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"


def report():
    if PINS[7207] != LOCK:
        raise ValueError("Inspection policy changed")
    f = io.load(p.DEST, LOCK)
    index = io.load(p.panel.src.DEST, PINS[7201])["index"]
    passed = io.load(p.panel.src.file(7206, "verify"), PINS[7206])["passed"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    return {
        "run": 7208,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7201, 7206, 7207)],
        "freeze": LOCK,
        "commit": COMMIT,
        "readers": p.READERS,
        "methods": p.POLICIES,
        "gaps0": (*clean.GAPS, "allDirect"),
        "gaps46": (*clean.GAPS, "originalFusion", "allDirect"),
        "layout": "Expected performance by prior, persistence, model, policy and reader. Differences for the primary prior averaged over persistence. The last control optimizes the direct reader and inspection method together.",
    }, evaluate(f["bank"], f["state"], mass, index, passed)


if __name__ == "__main__":
    io.save(DEST, *report())
