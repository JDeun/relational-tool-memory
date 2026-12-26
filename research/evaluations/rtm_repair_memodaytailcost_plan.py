"""R9492. Freeze the sequence of decisions independently of measured GPU timings."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaytailpair_data as pair
from rtm_prefix_locks import PINS
from rtm_repair_memodaytwinnative_score import left_ticks

REG = "b7dd7f53b132b986537f13f8a809a8771f34fe8b"
ARMS = ("shift", "off", "linear", "avgX", "avgZ")
IDS = (0, 2, 3, 6, 7)
NAMES = ("plan", "qwen", "gemma", "score", "verify")


def file(n, label):
    if n not in range(9492, 9497) or label != NAMES[n - 9492]:
        raise ValueError("Unknown timing stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytailcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9492]), PINS[n])


def report():
    bank = pair.read(9483)
    ticks = left_ticks(bank["old"], bank["prob"])[0, 0, 0]
    site = np.arange(32)
    rng = np.random.default_rng(949201)
    return {
        "run": 9492,
        "registration": REG,
        "sources": [PINS[9483]],
        "arms": ARMS,
        "seed": 949201,
        "layout": "First history, stale independent DP. Sites 0-15 first twin, 16-31 second. Randomize five paths inside each group of 16 answers. No truth or individual replies.",
    }, {
        "tick": ticks[site // 16, 1, site],
        "order": np.stack([rng.permutation(5) for _ in site]),
    }


if __name__ == "__main__":
    io.save(file(9492, "plan"), *report())
