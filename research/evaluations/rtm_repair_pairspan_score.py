"""R7316. Evaluate the paired span reader with a fixed comparison budget."""

import rtm_repair_pairspan_policy as p
from rtm_repair_queryfit_score import integrate, summarize

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7316, "score")
LOCK = "791627280eae0c661176bf6454c4c3b1ed5e9831b78a6a419e27f4d5ff1a3b83"
COMMIT = "59a2114970c7ee078737cbf82d9207799403ceaa"
GAPS = (
    "off",
    "relation",
    "fusion",
    "swapped",
    "output",
    "always",
    "opposite",
    "relationDirect",
    "spanDirect",
    "residualDirect",
    "pure",
)
__all__ = ["integrate", "summarize"]


def inputs():
    if LOCK != PINS[7315]:
        raise ValueError("Changed predictions")
    return (
        io.load(src.DEST, PINS[7312])["index"],
        io.load(p.DEST, LOCK),
        io.load(p.old.cal.file(7160, "score"), PINS[7160])["mass"][1],
    )


def report():
    return {
        "run": 7316,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7312, 7315)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Same layout as R7289. Uses paired, swapped and output-only reads at the same late block. Effects by remaining errors vs fusion. Inspections include 32 calibration calls.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
