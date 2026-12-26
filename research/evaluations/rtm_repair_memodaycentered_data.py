"""R8870–72. Estimate a response offset from the other task domain."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "ac64cb94493a453d957d07aaec7d7c08171504a4"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8870, 8873) or label != NAMES[n - 8870]:
        raise ValueError("Invalid centered study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycentered-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8870]), PINS[n])
