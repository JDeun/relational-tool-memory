"""R7175. Score new readers without changing the inspection or risk thresholds."""

import rtm_repair_querytrust_policy as p
from rtm_repair_causeuse_score import evaluate

io, PINS = p.io, p.PINS
DEST = p.file(7175, "score")
LOCK = "8834d07fc3446cd44d0d4a330946abdd2938a55dfc2706588c6f56c6331e4497"
COMMIT = "abf581082b5167dfeb9aadb03551b4a029007748"
GAPS = ("one", "bestFixed", "blind", "bestLateFused", "bestLateU", "bestDirect")


def report():
    if PINS[7174] != LOCK:
        raise ValueError("Changed data-dependent inspection rules")
    f = io.load(p.DEST, LOCK)
    data = io.load(p.panel.src.DEST, PINS[7168])
    passed = io.load(p.panel.src.file(7173, "verify"), PINS[7173])["passed"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    result = evaluate(f["bank"], f["state"], mass, data["index"], passed)
    return {
        "run": 7175,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7168, 7173, 7174)],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.POLICIES,
        "readers": p.READERS,
        "gaps": GAPS,
        "grid": p.old.cal.GRID.tolist(),
        "layout": "Same R7163 expected accuracy, wrong-label fractions, full and omitted-group comparisons. Internal reader 0 uses a fused late write, 23 uses both layers and 24 uses the late relation only. The last two policies use 32 additional observations.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
