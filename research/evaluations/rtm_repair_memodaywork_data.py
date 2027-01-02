"""R8733–35. Account for lengths and the minimum retained LRU payload."""

import rtm_repair_memodaybytes_data as measured

io, PINS = measured.io, measured.PINS
REG = "4cec49177ad1a4509019c22cf08570eb542cacbd"
NAMES = ("tokens", "score", "verify")


def file(n, label):
    if n not in range(8733, 8736) or NAMES[n - 8733] != label:
        raise ValueError("Invalid workload round")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaywork-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8733]), PINS[n])
