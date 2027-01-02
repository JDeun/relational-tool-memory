"""Candidate-independent digit offsets on a single cached state."""

import rtm_regex_alert as io
import rtm_repair_memodaybranch_data as prior
from rtm_prefix_locks import PINS

ARMS = prior.ARMS

REG = "b5c659683c4119c7c9e882f4389abf53af1a1d94"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8810, 8813) or label != NAMES[n - 8810]:
        raise ValueError("Invalid offset study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayoffset-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8810]), PINS[n])
