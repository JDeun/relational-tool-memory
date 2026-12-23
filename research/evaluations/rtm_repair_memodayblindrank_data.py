"""R9430. Observationally indistinguishable top ranks and shifted boundaries."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayscalelog_data as history
from rtm_prefix_locks import PINS
from rtm_repair_memodayblindrank_worlds import make

REG = "83e3bc1e8a201298edb91e163d1bc07ef72b4485"
NAMES = ["data", "measure", "policy", "score", "verify"]
WORLDS = ("stable", "second", "first", "front", "shift", "third", "independent")
PANELS = ("top", "uniform", "front", "all")
ARMS = ("keep", "ignore", "overwrite", "majority", "table", "mixture")


def file(n, label):
    if n not in range(9430, 9435) or label != NAMES[n - 9430]:
        raise ValueError("Invalid blind rank stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayblindrank-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9430]), PINS[n])


def report():
    route = history.read(9329)["route"]
    rows = [make(route, 9430000 + i) for i in range(128)]
    return {
        "run": 9430,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9430000, 9430127],
        "worlds": WORLDS,
        "panels": PANELS,
        "layout": "All ranks zero-based. Flips at [8,16), [0,8), [0,16), [10,18) and [16,24). One shared fault per address sampled independently at 1/8.",
    }, {k: np.stack([row[k] for row in rows]) for k in rows[0]} | {"route": route}


if __name__ == "__main__":
    io.save(file(9430, "data"), *report())
