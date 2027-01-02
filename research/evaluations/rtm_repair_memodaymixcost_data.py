"""Single-pass resource comparison on the sealed R9599 questions."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "7e762022376ed67c636158131b3c8ffa4046aa37"
NAMES = ("qwen", "gemma", "cost", "check")
ARMS = ("graded", "gradedX", "gradedZ", "hard", "hardX", "hardZ", "contrast")


def file(n, label):
    if n not in range(9604, 9608) or label != NAMES[n - 9604]:
        raise ValueError("Unexpected single-pass cost stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymixcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9604]), PINS[n])
