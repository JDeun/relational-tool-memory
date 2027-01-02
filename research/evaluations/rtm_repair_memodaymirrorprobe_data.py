"""R9400. Three latent causes with the same first seven responses."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as source
from rtm_prefix_locks import PINS

REG = "07a1963a7562e7d1879a59adfbed75831740a109"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9400, 9404) or label != NAMES[n - 9400]:
        raise ValueError("Invalid memodaymirrorprobe stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymirrorprobe-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9400]), PINS[n])


def report():
    route = source.previous.scale.read(9329)["route"]
    rows = [source.generate(route, 9400000 + i) for i in range(128)]
    damage = np.random.default_rng(940001).integers(7, size=128)
    return {
        "run": 9400,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9400000, 9400127],
        "seed": 940001,
        "worlds": source.WORLDS,
        "layout": "Base directions and a rank in the first seven. True change flips this relation. Local and shared staleness keep it fixed.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]} | {
        "route": route,
        "damage": damage,
    }


if __name__ == "__main__":
    io.save(file(9400, "data"), *report())
