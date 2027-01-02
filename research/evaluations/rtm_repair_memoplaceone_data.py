"""R8239. Bind both one-token placements to exactly the same inputs as R8230."""

import rtm_repair_memomentor_data as previous

io, PINS, MODELS, SEED, ARMS, public = (
    previous.io,
    previous.PINS,
    previous.MODELS,
    previous.SEED,
    previous.ARMS,
    previous.public,
)
old = previous.old
REG = "c4cf4de90a963af3fd6a16b0af2dad034fb51a18"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoplaceone-{label}.json"


DEST = file(8239, "data")


def report():
    d = public(io.load(previous.DEST, PINS[8230]))
    return {
        "run": 8239,
        "registration": REG,
        "sources": [PINS[8230]],
        "seed": SEED,
        "layout": "Same input as R8230. Frozen four-token and no-writing captures will be reused. No held-out responses.",
    }, d


if __name__ == "__main__":
    io.save(DEST, *report())
