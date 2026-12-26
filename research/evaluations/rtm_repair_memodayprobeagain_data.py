"""R9352. Test selective rereads without any fault labels at decision time."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaylatentgroup_data as latent
from rtm_prefix_locks import PINS

REG = "5252eca8ea3be95bb092f1db1ae6780052830f82"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9352, 9356) or label != NAMES[n - 9352]:
        raise ValueError("Invalid memodayprobeagain stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayprobeagain-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9352]), PINS[n])


def report():
    route = latent.previous.scale.read(9329)["route"]
    histories = [latent.generate(route, 9352000 + i) for i in range(128)]
    return {
        "run": 9352,
        "registration": REG,
        "sources": [PINS[9329]],
        "seedRange": [9352000, 9352127],
        "worlds": latent.WORLDS,
        "layout": "Independent historical incidents and current events using the R9338 process.",
    }, {k: np.stack([h[k] for h in histories]) for k in histories[0]} | {"route": route}


if __name__ == "__main__":
    io.save(file(9352, "data"), *report())
