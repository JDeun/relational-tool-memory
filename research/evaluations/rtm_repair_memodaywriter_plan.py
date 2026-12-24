"""R9552. Freeze the sequence of decisions independently of measured GPU timings."""

import numpy as np
import rtm_repair_memodaywriter_data as m
from rtm_repair_memodaytwinnative_score import left_ticks


def report():
    bank = m.read(9551)
    ticks = left_ticks(bank["old"], bank["prob"])[0, 0, 0]
    site = np.arange(32)
    rng = np.random.default_rng(955201)
    return {
        "run": 9552,
        "registration": m.REG,
        "sources": [m.PINS[9551]],
        "arms": m.ARMS[:8],
        "seed": 955201,
        "layout": "First history, stale independent DP. Sites 0-15 first twin, 16-31 second. Randomize eight paths inside each group of 16 answers. No truth or individual replies.",
    }, {
        "tick": ticks[site // 16, 1, site],
        "order": np.stack([rng.permutation(8) for _ in site]),
    }


if __name__ == "__main__":
    m.io.save(m.file(9552, "plan"), *report())
