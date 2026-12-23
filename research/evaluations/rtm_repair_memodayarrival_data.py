"""Arrival-time sensitivity of a fixed measured service trace."""

import rtm_regex_alert as io
import rtm_repair_memodayserve_data as prior
from rtm_prefix_locks import PINS

ARMS = prior.ARMS

REG = "f05de4e3796b15e35ec68ebf72c39721f6d63435"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8775, 8778) or label != NAMES[n - 8775]:
        raise ValueError("Invalid arrival sensitivity study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayarrival-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8775]), PINS[n])
