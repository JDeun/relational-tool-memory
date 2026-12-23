"""Sealed diagnostic choices for R8648–50."""

import rtm_repair_memodayboth_data as prior

REG, io, PINS = prior.REG, prior.io, prior.PINS
NAMES = ("policy", "score", "verify")
ARMS = (
    "internal",
    "gateOrder",
    "random",
    "disagrees",
    "direct",
    "matchedDirect",
    "noProbe",
)


def file(n, label):
    if n not in range(8648, 8651) or label != NAMES[n - 8648]:
        raise ValueError("Unexpected probe run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayprobe-{label}.json"


def read(n):
    if n not in range(8648, 8651):
        raise ValueError("Unexpected probe run")
    return io.load(file(n, NAMES[n - 8648]), PINS[n])
