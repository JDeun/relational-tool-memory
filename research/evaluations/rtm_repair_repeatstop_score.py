"""R7211. Check savings and predictive accuracy without changing the price."""

import rtm_repair_repeatstop_policy as p
from rtm_repair_stopaudit_score import compare, integrate

src, io, PINS = p.src, p.io, p.PINS
DEST = p.file(7211, "score")
LOCK = "bd14403396d72e58d919deb469b9e6e786f4949e01c90ab9b506623791a196be"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"


def report():
    if PINS[7210] != LOCK:
        raise ValueError("Stopping policy changed")
    f = io.load(p.DEST, LOCK)
    bank = io.load(src.DEST, PINS[7207])["bank"]
    index = io.load(src.panel.src.DEST, PINS[7201])["index"]
    mass = io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    prior = io.load(src.file(7208, "score"), PINS[7208])
    passed = io.load(src.file(7209, "verify"), PINS[7209])["passed"]
    a = integrate(f["calls"], f["state"], bank, mass, index)
    return {
        "run": 7211,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7201, 7207, 7208, 7209, 7210)],
        "freeze": LOCK,
        "commit": COMMIT,
        "prices": p.PRICE.tolist(),
        "readers": src.READERS,
        "layout": "Usage is the target-call distribution, excluding 32 calibration calls. Budget is per slot. Nonadaptive splits are chosen after averaging over persistence. Gaps per model, price and internal candidate against full, randomized, and best direct with the same stopping decisions. Both applies to price .01.",
    }, {**a, **compare(a, prior, passed)}


if __name__ == "__main__":
    io.save(DEST, *report())
