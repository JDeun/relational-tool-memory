"""Separate relational evidence from the common language correction."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "3a9d55e2a21349d46485b5a873230e9d1d75a68e"
NAMES = ("qwen", "gemma", "policy", "score", "verify", "cost", "check")
TIMED = (0, 1, 3, 4, 5, 6, 7, 8, 9, 20, 21)
ARMS = (
    "split",
    "common",
    "off",
    "splitX",
    "splitZ",
    "splitPlainX",
    "splitPlainZ",
    "splitPost",
    "allGate",
    "cause",
    "pooled",
    "swap",
    "prior",
    "reverse",
    "graded",
    "gradedX",
    "gradedZ",
    "gradedPlainX",
    "gradedPlainZ",
    "gradedPost",
    "causeX",
    "causeZ",
    "pooledCommon",
    "soft",
)


def file(n, label):
    if n not in range(9629, 9636) or label != NAMES[n - 9629]:
        raise ValueError("Unexpected correction selection stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycausesplit-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9629]), PINS[n])
