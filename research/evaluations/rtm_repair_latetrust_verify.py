"""R7194. Reconstruct corrections and count state-conditional outcomes."""

import rtm_repair_latetrust_score as score
from rtm_repair_causeuse_counts import totals
from rtm_repair_causeuse_verify import validate
from rtm_repair_latepair_counts import transfer
from rtm_repair_latepair_verify import verify
from rtm_repair_querytrust_verify import rebuild

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7194, "verify")


def audit(bank, state, mass, index, passed, result):
    expected = transfer(bank, state, mass, index)
    wrong = totals(bank[:, :, :25], state, mass, index, passed)["wrong"]
    expected["wrong"] = wrong
    verify(result, expected, passed, wrong[0].mean(0))


def report():
    from rtm_repair_latepair_tools import execute

    alpha = io.load(p.old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(p.old.cal.DEST, PINS[7159])["estimate"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"]
    data = io.load(p.panel.src.DEST, PINS[7186])
    bank = io.load(p.panel.DEST, PINS[7189])["bank"]
    passed = io.load(p.panel.src.file(7191, "verify"), PINS[7191])["passed"]
    f = io.load(p.DEST, PINS[7192])
    result = io.load(score.DEST, PINS[7193])
    q, state = rebuild(data["gram"], alpha, estimate)
    sizes = validate(f, (q, state, bank), data["historyExample"], execute)
    audit(bank, state, mass, data["index"], passed, result)
    return {
        "run": 7194,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7126, 7159, 7160, 7186, 7189, 7191, 7192, 7193)],
        "layout": "Independent reply matches, posterior edits, integer frequency reconstruction and control selection.",
    }, {"matched": sizes, "passed": passed, "both": result["both"]}


if __name__ == "__main__":
    io.save(DEST, *report())
