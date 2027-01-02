"""R8095. Seal equal-budget pair selection before calling any extra tool."""

import rtm_repair_memotopic_data as source
import rtm_repair_memotopicroute_policy as route
from rtm_repair_memotopic_direct import NAMES
from rtm_repair_memotopiccheck_select import select

io, PINS = source.io, source.PINS
REG = "c29e34afa6dbc962882aa0795079d4d17a5c1f79"
ARMS = ("slot", "external", "off", *NAMES, "initialRule", "slotRule", "externalRule")
SIGNALS = (
    "slotProbability",
    "externalProbability",
    "slotMargin",
    "externalMargin",
    "initialMargin",
    "channelVote",
    "uniform",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotopiccheck-{label}.json"


DEST = file(8095, "policy")


def report():
    y = io.load(source.file(8089, "policy"), PINS[8089])
    h = io.load(route.DEST, PINS[8092])
    return {
        "run": 8095,
        "registration": REG,
        "sources": [PINS[8089], PINS[8092]],
        "arms": ARMS,
        "signals": SIGNALS,
        "layout": "Four ambiguous rows per pair. Select eight pairs per confidence signal with one shared tie order. No probe result, test label or service identity used for allocation.",
    }, select(y, h)


if __name__ == "__main__":
    io.save(DEST, *report())
