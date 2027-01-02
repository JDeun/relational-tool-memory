"""R7209. Confirm the observed signs and conditional expected outcomes."""

import rtm_repair_repeattrust_score as score
from rtm_repair_latetrust_verify import audit, rebuild, validate

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7209, "verify")


def report():
    from rtm_repair_repeatlate_tools import execute

    alpha = io.load(p.old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(p.old.cal.DEST, PINS[7159])["estimate"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    data = io.load(p.panel.src.DEST, PINS[7201])
    bank = io.load(p.panel.DEST, PINS[7204])["bank"]
    passed = io.load(p.panel.src.file(7206, "verify"), PINS[7206])["passed"]
    f = io.load(p.DEST, PINS[7207])
    result = io.load(score.DEST, PINS[7208])
    q, state = rebuild(data["gram"], alpha, estimate)
    sizes = validate(f, (q, state, bank), data["historyExample"], execute)
    audit(bank, state, mass, data["index"], passed, result)
    return {
        "run": 7209,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7126, 7159, 7160, 7201, 7204, 7206, 7207, 7208)],
        "layout": "Independent reply matches, posterior edits, integer frequency reconstruction and control selection.",
    }, {"matched": sizes, "passed": passed, "both": result["both"]}


if __name__ == "__main__":
    io.save(DEST, *report())
