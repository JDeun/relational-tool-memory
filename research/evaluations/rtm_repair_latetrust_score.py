"""R7193. Integrate target and calibration errors after freezing posterior edits."""

import rtm_repair_latepair_score as clean
import rtm_repair_latetrust_policy as p
from rtm_repair_causeuse_score import expectations

io, PINS = p.io, p.PINS
DEST = p.file(7193, "score")
LOCK = "2fc542b1f24bff4226204c79c017e2a274f67500ee509cfa7fe8bc639ec4fad0"
COMMIT = "fde26f71ed304e9ecaac9bcabe82025090004bd1"


def evaluate(bank, state, mass, index, passed):
    rows, wrong = expectations(bank, state, mass, index, passed, 68)
    primary = rows[:, 0].mean(1)
    risk = wrong[0].mean(0)
    safe = (
        risk[1] - risk[6] >= 0.01 - clean.EPS and risk[6] <= risk[:5].min() + clean.EPS
    )
    result = {"mean": rows.mean(0), "wrong": wrong, **clean.contrasts(primary, True)}
    return clean.gates(result, passed, True, safe)


def report():
    if PINS[7192] != LOCK:
        raise ValueError("Inspection policy changed")
    f = io.load(p.DEST, LOCK)
    index = io.load(p.panel.src.DEST, PINS[7186])["index"]
    passed = io.load(p.panel.src.file(7191, "verify"), PINS[7191])["passed"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    return {
        "run": 7193,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7186, 7191, 7192)],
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
