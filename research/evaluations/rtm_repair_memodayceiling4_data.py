"""R8925–26. Finite action ceilings conditional on existing responses."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "9be2cf16d34a33f817b05974b07e3f13afe04620"
NAMES = ("score", "verify")


def file(n, label):
    if n not in range(8925, 8927) or label != NAMES[n - 8925]:
        raise ValueError("Invalid ceiling4 study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayceiling4-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8925]), PINS[n])
