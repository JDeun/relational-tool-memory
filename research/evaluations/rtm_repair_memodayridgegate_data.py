"""R8880–83. Transfer a linear readout and a source reliability estimate."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "31149605b27b1985f7f3d0322c86be7924016a45"
NAMES = ("fit", "policy", "score", "verify")


def file(n, label):
    if n not in range(8880, 8884) or label != NAMES[n - 8880]:
        raise ValueError("Invalid ridgegate study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayridgegate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8880]), PINS[n])
