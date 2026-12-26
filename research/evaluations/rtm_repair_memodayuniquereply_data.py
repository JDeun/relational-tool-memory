"""R9356. Test selective rereads without any fault labels at decision time."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as latent
from rtm_prefix_locks import PINS

REG = "188c67b3871d1150bf56fd1ee16b6709f4d1a11c"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9356, 9360) or label != NAMES[n - 9356]:
        raise ValueError("Invalid memodayuniquereply stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayuniquereply-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9356]), PINS[n])


def report():
    route = latent.previous.scale.read(9329)["route"]
    histories = [latent.generate(route, 9356000 + i) for i in range(128)]
    return {
        "run": 9356,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9356000, 9356127],
        "worlds": latent.WORLDS,
        "layout": "Independent historical incidents and current events using the R9338 process.",
    }, {k: np.stack([h[k] for h in histories]) for k in histories[0]} | {"route": route}


if __name__ == "__main__":
    io.save(file(9356, "data"), *report())
