"""R9343. A fresh register for a test of competing source explanations."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as latent
from rtm_prefix_locks import PINS

REG = "e73a2e9939c935d4bf72a5635e245975644bda11"
NAMES = ["data", "measure", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9343, 9348) or label != NAMES[n - 9343]:
        raise ValueError("Invalid memodaycompete stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycompete-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9343]), PINS[n])


def report():
    route = latent.previous.scale.read(9329)["route"]
    histories = [latent.generate(route, 9343000 + i) for i in range(128)]
    return {
        "run": 9343,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9343000, 9343127],
        "worlds": latent.WORLDS,
        "layout": "Independent historical incidents and current events using the R9338 process.",
    }, {k: np.stack([h[k] for h in histories]) for k in histories[0]} | {"route": route}


if __name__ == "__main__":
    io.save(file(9343, "data"), *report())
