"""R8227. Fix the expected handling of a source report across a regime change."""

import rtm_repair_memobudgetask_policy as source
from rtm_repair_memofreshaudit_weights import weights

io, PINS = source.io, source.PINS
REG = "93d34f628b0864c0ec3a990774e49e93194965d4"
STRATEGIES = ("aware", "pool", "old", "fresh", "trust", "skip")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofreshaudit-{label}.json"


DEST = file(8227, "policy")


def report():
    branches = io.load(source.DEST, PINS[8221])["table"]
    return {
        "run": 8227,
        "registration": REG,
        "sources": [PINS[8221]],
        "readers": source.READERS,
        "strategies": STRATEGIES,
        "switch": [0.02, 0.5],
        "layout": "Freeze allocations without observing the target answer. Integrate over the latent state, four separate known-case audits and report errors.",
    }, {"weights": weights(), "table": branches}


if __name__ == "__main__":
    io.save(DEST, *report())
