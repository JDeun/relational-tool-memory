"""R8760–62. Expected value of checking an observation under a known simulator."""

from fractions import Fraction as F

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "ed41f503bf4417d51d79c07a713fbd945a0b70a8"
NAMES = ("policy", "score", "verify")
ARMS = ("first", "random", "conflict", "changedOrConflict", "ranked", "selective")
SWITCH = (F(0), F(1, 10), F(1, 4), F(1, 2))
ERROR = (F(0), F(1, 10), F(1, 4))


def file(n, label):
    if n not in range(8760, 8763) or label != NAMES[n - 8760]:
        raise ValueError("Invalid audit risk calculation")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayriskorder-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8760]), PINS[n])
