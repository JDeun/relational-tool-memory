"""R8920–22. History-dependent binding strength with fixed quotas."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "99041f4a6896e5cfb028c6095acd4b3d36c64d39"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8920, 8923) or label != NAMES[n - 8920]:
        raise ValueError("Invalid strength study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaystrength-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8920]), PINS[n])
