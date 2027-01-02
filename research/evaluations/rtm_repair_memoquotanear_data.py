"""R8056. Frozen R8050 inputs for the write position update."""

import rtm_repair_memoquotapair_data as base

io, PINS, MODELS, ARMS, public, SEED = (
    base.io,
    base.PINS,
    base.MODELS,
    base.ARMS,
    base.public,
    base.SEED,
)
REG = "fd0456e0aba8f005d1ac99ee846886f9057d4237"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotanear-{label}.json"


DEST = file(8056, "data")


def report():
    return {
        "run": 8056,
        "registration": REG,
        "sources": [PINS[8050]],
        "layout": "Unchanged data, fit schedule and public evidence for the new write position.",
    }, io.load(base.DEST, PINS[8050])


if __name__ == "__main__":
    io.save(DEST, *report())
