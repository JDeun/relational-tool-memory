"""R9404. Five paired causes with a balanced single-code fault."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as source
from rtm_prefix_locks import PINS

REG = "4c2d021397f71fad8b3ea416ab602bdff36a20c6"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9404, 9408) or label != NAMES[n - 9404]:
        raise ValueError("Invalid memodayblindmirror stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayblindmirror-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9404]), PINS[n])


def report():
    route = source.previous.scale.read(9329)["route"]
    rows = [source.generate(route, 9404000 + i) for i in range(128)]
    damage = np.random.default_rng(940401).integers(7, size=128)
    return {
        "run": 9404,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9404000, 9404127],
        "seed": 940401,
        "worlds": source.WORLDS,
        "layout": "Base directions and a rank in the first seven. Actual change, stale one, stale both, stale zero and clean.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]} | {
        "route": route,
        "damage": damage,
    }


if __name__ == "__main__":
    io.save(file(9404, "data"), *report())
