"""R8923–24. Time and energy with initial readout fitting charged in full."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "527aab11fff5ab526a8cb21c5469816544a5d0d6"
NAMES = ("score", "verify")


def file(n, label):
    if n not in range(8923, 8925) or label != NAMES[n - 8923]:
        raise ValueError("Invalid payoff study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypayoff-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8923]), PINS[n])
