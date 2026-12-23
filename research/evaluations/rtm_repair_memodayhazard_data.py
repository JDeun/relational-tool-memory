"""R8664–66. The transition process may change after the verified history."""

import rtm_repair_memodaystatus_data as prior

REG = "c4d434a35a028dacf2d378ee0a21001b5b57329c"
io, PINS = prior.io, prior.PINS
NAMES = ("policy", "score", "verify")
SEED = 866401


def file(n, label):
    if n not in range(8664, 8667) or label != NAMES[n - 8664]:
        raise ValueError("Unknown history test")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayhazard-{label}.json"


def read(n):
    if n not in range(8664, 8667):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8664]), PINS[n])
