"""R9361. Fresh incidents after freezing the trust table."""

import numpy as np
import rtm_repair_memodayconfidencelog_fit as m


def report():
    m.read(9360)
    route = m.previous.latent.previous.scale.read(9329)["route"]
    histories = [m.previous.latent.generate(route, 9361000 + i) for i in range(128)]
    return {
        "run": 9361,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9360)],
        "seedRange": [9361000, 9361127],
        "worlds": m.previous.latent.WORLDS,
        "layout": "New paired records and incident stream after freezing calibration.",
    }, {k: np.stack([h[k] for h in histories]) for k in histories[0]} | {"route": route}


if __name__ == "__main__":
    m.io.save(m.file(9361, "data"), *report())
