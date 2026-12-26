"""R8901–03. Trust-based internal filtering and error-location bounds."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "b81405d506da614443989de74eabd71ac94a6fcf"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8901, 8904) or label != NAMES[n - 8901]:
        raise ValueError("Invalid valvebound study")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayvalvebound-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8901]), PINS[n])
