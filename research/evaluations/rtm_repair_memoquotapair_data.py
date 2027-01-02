"""R8050. Frozen R8041 inputs for the interaction-only update."""

import rtm_repair_memoquotaact_data as base

io, PINS, MODELS, ARMS, public, SEED = (
    base.io,
    base.PINS,
    base.MODELS,
    base.ARMS,
    base.public,
    base.SEED,
)
REG = "53689c5b1c73ac58a0147977329afb04932b93b5"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotapair-{label}.json"


DEST = file(8050, "data")


def report():
    return {
        "run": 8050,
        "registration": REG,
        "sources": [PINS[8041]],
        "layout": "Unchanged data, fit schedule and public evidence for the paired encoder.",
    }, io.load(base.DEST, PINS[8041])


if __name__ == "__main__":
    io.save(DEST, *report())
