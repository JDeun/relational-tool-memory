"""R9416. Five paired causes with a balanced single-code fault."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as source
from rtm_prefix_locks import PINS

REG = "6d6a1b081152aefdb86c86b01afd9dfe063a0119"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9416, 9420) or label != NAMES[n - 9416]:
        raise ValueError("Invalid memodaycompact stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycompact-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9416]), PINS[n])


def report():
    route = source.previous.scale.read(9329)["route"]
    rows = [source.generate(route, 9416000 + i) for i in range(128)]
    damage = np.random.default_rng(941601).integers(7, size=128)
    return {
        "run": 9416,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9416000, 9416127],
        "seed": 941601,
        "worlds": source.WORLDS,
        "layout": "Base directions and a rank in the first seven. Actual change, stale one, stale both, stale zero and clean.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]} | {
        "route": route,
        "damage": damage,
    }


if __name__ == "__main__":
    io.save(file(9416, "data"), *report())
