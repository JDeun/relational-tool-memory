"""R8911–12. Compare first and later request times and costs in matched runs."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "6a548f0b00eeb07a55055f46cc630bfd31df66ec"
NAMES = ("score", "verify")


def file(n, label):
    if n not in range(8911, 8913) or label != NAMES[n - 8911]:
        raise ValueError("Invalid reusecost study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreusecost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8911]), PINS[n])
