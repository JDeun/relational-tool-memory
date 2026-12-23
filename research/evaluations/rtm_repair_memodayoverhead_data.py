"""R8820–22. Common serial overhead and useful throughput."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

SEED = 882001

REG = "f1e720cc27b873b658ed5aa0a285a190f28e56f2"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8820, 8823) or label != NAMES[n - 8820]:
        raise ValueError("Invalid overhead study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayoverhead-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8820]), PINS[n])
