"""R8137. A single independent replication for four calibration outcomes."""

import rtm_repair_memooriginbound_policy as first
from rtm_repair_memooriginbound_calibration import beliefs, generate

io, PINS = first.io, first.PINS
REG = "97a8eb2dea152f6886964bb59d06e4e61afc6e68"
SEED = 813701
N = 524288


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memooriginrepeat-{label}.json"


DEST = file(8137, "policy")


def design(n):
    c = generate(SEED, 4, n)
    return {"counts": c, "belief": beliefs(c)}


def report():
    return {
        "run": 8137,
        "registration": REG,
        "sources": [],
        "seed": SEED,
        "groups": N,
        "layout": "Fresh independent calibration groups, four observations per reporter, no reuse of R8134 samples.",
    }, design(N)


if __name__ == "__main__":
    io.save(DEST, *report())
