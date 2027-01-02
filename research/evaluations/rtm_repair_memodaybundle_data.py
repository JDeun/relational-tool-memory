"""R9188. Reveal demand and the line recovered from history, before live outcomes."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydemand_data as demand  # noqa: F401
import rtm_repair_memodayninth_data as ninth  # noqa: F401
import rtm_repair_memodayquerysign_data as source  # noqa: F401
import rtm_repair_memodayresidualsign_data as fresh  # noqa: F401
from rtm_prefix_locks import PINS
from rtm_repair_memodaywal_route import discover

REG = "cc235d5d0029a2301c14990f107cb251db0fe20c"
NAMES = ("data", "measure", "score", "verify")
ARMS = ("stop", "always", "alwaysBundled", "cappedBundled", "targetBundled")


def file(n, label):
    if n not in range(9188, 9192) or label != NAMES[n - 9188]:
        raise ValueError("Unknown live bundle stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaybundle-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9188]), PINS[n])


def report():
    history = np.empty((64, 31, 32), np.int8)
    weight = np.ones((64, 32), int)
    for i in range(64):
        rng = np.random.default_rng(9189000 + i)
        pos = rng.permutation(32)
        cuts = rng.permutation(np.arange(1, 32))
        history[i] = (pos[None, :] >= cuts[:, None]) ^ rng.integers(2, size=(31, 1))
        heavy = np.random.default_rng([918903, i]).permutation(32)[:4]
        weight[i, heavy] = 9
    order = np.stack([discover(h) for h in history])
    return {
        "run": 9188,
        "registration": REG,
        "sources": [PINS[9128]],
        "seeds": [9189000, 918903],
        "layout": "Only histories, the inferred order of sites, and current public weights. No change map or future observation enters dispatch planning.",
    }, {"history": history, "order": order, "weight": weight}


if __name__ == "__main__":
    io.save(file(9188, "data"), *report())
