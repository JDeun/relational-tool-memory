"""R8677–80. Same archived prompts, fresh orders and delayed reliability audits."""

import rtm_repair_memodayepisode_data as prior

REG = "1a907b2d6c7f179bb6f7717d2cadd2f173947ff3"
io, PINS = prior.io, prior.PINS
NAMES = ("policy", "observe", "score", "verify")
ARMS = (
    "filter",
    "static",
    "lastEight",
    "random",
    "riskOnly",
    "noCheck",
    "stateKnown",
    "text1",
    "hidden001",
    "dictionary",
    "alwaysCarrier",
    "matched",
    "off",
)
SEED = 867701


def file(n, label):
    if n not in range(8677, 8681) or label != NAMES[n - 8677]:
        raise ValueError("Unknown delayed-audit test")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylag-{label}.json"


def read(n):
    if n not in range(8677, 8681):
        raise ValueError("Unknown delayed-audit run")
    return io.load(file(n, NAMES[n - 8677]), PINS[n])
