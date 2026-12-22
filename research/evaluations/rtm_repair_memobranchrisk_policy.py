"""R8251. Freeze each reader's path for both possible reports, without observing the reply."""

import rtm_repair_memoselectreport_policy as previous
from rtm_repair_memobranchrisk_choose import choose

io, PINS = previous.io, previous.PINS
REG = "a665dc784416107e840f40e7db6ee9517511ae1b"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobranchrisk-{label}.json"


DEST = file(8251, "policy")


def report():
    raw = io.load(previous.p.file(8242, "policy"), PINS[8242])
    ref = io.load(previous.DEST, PINS[8248])
    return {
        "run": 8251,
        "registration": REG,
        "sources": [PINS[n] for n in (8242, 8248)],
        "readers": previous.READERS,
        "layout": "Offline reader-specific route for each possible report. All seven state predictions for each branch are available. No scoring labels used.",
    }, choose(raw["scores"], raw["states"], raw["choice"], ref["table"])


if __name__ == "__main__":
    io.save(DEST, *report())
