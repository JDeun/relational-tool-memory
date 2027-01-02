"""R9411. Five paired causes with a balanced single-code fault."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as source
from rtm_prefix_locks import PINS

REG = "dc4526f739a0139abdad41755f010b451255a06d"
NAMES = ["data", "plan", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9411, 9416) or label != NAMES[n - 9411]:
        raise ValueError("Invalid memodayplanlookup stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayplanlookup-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9411]), PINS[n])


def report():
    route = source.previous.scale.read(9329)["route"]
    rows = [source.generate(route, 9411000 + i) for i in range(128)]
    damage = np.random.default_rng(941101).integers(7, size=128)
    return {
        "run": 9411,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9411000, 9411127],
        "seed": 941101,
        "worlds": source.WORLDS,
        "layout": "Base directions and a rank in the first seven. Actual change, stale one, stale both, stale zero and clean.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]} | {
        "route": route,
        "damage": damage,
    }


if __name__ == "__main__":
    io.save(file(9411, "data"), *report())
