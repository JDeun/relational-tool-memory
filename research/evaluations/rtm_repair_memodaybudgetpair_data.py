"""R8823–25. Allocate the extra cache using evidence only."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "f0dfcec68856e0af9c56febff7852bab044a3e9a"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8823, 8826) or label != NAMES[n - 8823]:
        raise ValueError("Invalid budgetpair study")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybudgetpair-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8823]), PINS[n])
