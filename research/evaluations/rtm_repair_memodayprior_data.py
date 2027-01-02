"""R8674–76. Noisy past deliveries, current status held fixed."""

import rtm_repair_memodayepisode_data as prior

REG = "c08f05af09c65b4f4a0b187c1b75680409e90e9f"
io, PINS = prior.io, prior.PINS
NAMES = ("policy", "score", "verify")
ARMS = (
    "equalRisk",
    "risk",
    "stale",
    "random",
    "randomEqual",
    "text1",
    "hidden001",
    "dictionary",
    "alwaysCarrier",
)


def file(n, label):
    if n not in range(8674, 8677) or NAMES[n - 8674] != label:
        raise ValueError("Unexpected historical audit")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayprior-{label}.json"


def read(n):
    if n not in range(8674, 8677):
        raise ValueError("Unexpected run")
    return io.load(file(n, NAMES[n - 8674]), PINS[n])
