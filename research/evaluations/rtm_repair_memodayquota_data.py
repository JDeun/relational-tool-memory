"""R8867–69. Routing under a fixed quota of dual-report policies."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "27c8e61fd2a607862810c2b723c3ff78b41a76d0"
ARMS = (
    "direct",
    "copy",
    "explicit",
    "off",
    "riskCopy",
    "riskExplicit",
    "riskOff",
    "uniformCopy",
    "uniformExplicit",
    "uniformOff",
)
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8867, 8870) or label != NAMES[n - 8867]:
        raise ValueError("Invalid quota study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayquota-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8867]), PINS[n])
