"""R9520. Freeze the sequence of decisions independently of measured GPU timings."""

import numpy as np
import rtm_repair_memodayearlygate_data as m
from rtm_repair_memodaytwinnative_score import left_ticks


def report():
    bank = m.read(9519)
    ticks = left_ticks(bank["old"], bank["prob"])[0, 0, 0]
    site = np.arange(32)
    rng = np.random.default_rng(952001)
    return {
        "run": 9520,
        "registration": m.REG,
        "sources": [m.PINS[9519]],
        "arms": m.ARMS[:7],
        "seed": 952001,
        "layout": "First history, stale independent DP. Sites 0-15 first twin, 16-31 second. Randomize seven paths inside each group of 16 answers. No truth or individual replies.",
    }, {
        "tick": ticks[site // 16, 1, site],
        "order": np.stack([rng.permutation(7) for _ in site]),
    }


if __name__ == "__main__":
    m.io.save(m.file(9520, "plan"), *report())
