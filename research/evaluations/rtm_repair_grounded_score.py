"""R7304. Evaluate the two-layer reader with a fixed comparison budget."""

import rtm_repair_grounded_policy as p
from rtm_repair_queryfit_score import integrate, summarize

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7304, "score")
LOCK = "e583c2c03088fb089ad480183b2ae6ebf64f5e60b6f9078bcc60eeb82e857b6b"
COMMIT = "a349587c1bf12b7d5ba5ba190aa3d4ccd2e70893"
GAPS = (
    "off",
    "relation",
    "fusion",
    "reverse",
    "late",
    "always",
    "opposite",
    "relationDirect",
    "learnedDirect",
    "residualDirect",
    "pure",
)
__all__ = ["integrate", "summarize"]


def inputs():
    if LOCK != PINS[7303]:
        raise ValueError("Changed predictions")
    return (
        io.load(src.DEST, PINS[7300])["index"],
        io.load(p.DEST, LOCK),
        io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1],
    )


def report():
    return {
        "run": 7304,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7300, 7303)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Same layout as R7289. Uses learned signal, its middle reversal and late-only write. Effects by remaining errors vs fusion. Inspections include 32 calibration calls.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
