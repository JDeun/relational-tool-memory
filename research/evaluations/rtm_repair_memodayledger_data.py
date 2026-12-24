"""R9509. Fresh histories for a single authoritative query in a budget of eight."""

import rtm_regex_alert as io
import rtm_repair_memodayscalelog_data as history
import rtm_repair_memodaytwincache_data as twin
from rtm_prefix_locks import PINS

REG = "dafa1ad33733cc6b7f4dff38f22c41d781b3a42f"
NAMES = ("data", "measure", "score", "verify", "transfer")
ARMS = ("conflict", "first", "new", "cache")


def file(n, label):
    if n not in range(9509, 9514) or label != NAMES[n - 9509]:
        raise ValueError("Unexpected ledger stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayledger-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9509]), PINS[n])


def report():
    return {
        "run": 9509,
        "registration": REG,
        "sources": [PINS[9329]],
        "seed": 950901,
        "layout": "R9453 histories with a fresh seed. Only the shared-error copy is queried. Both twins have identical stale cache replies.",
    }, twin.generate(history.read(9329)["route"], 950901)


if __name__ == "__main__":
    io.save(file(9509, "data"), *report())
