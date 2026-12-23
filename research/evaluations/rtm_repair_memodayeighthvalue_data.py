"""R9396. Freeze independent histories after choosing the policy."""

import numpy as np
import rtm_repair_memodayeighthvalue_fit as m


def report():
    m.read(9395)
    source = m.prior.latent
    route = source.previous.scale.read(9329)["route"]
    rows = [source.generate(route, 9396000 + i) for i in range(128)]
    return {
        "run": 9396,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9395)],
        "seedRange": [9396000, 9396127],
        "worlds": source.WORLDS,
        "layout": "Frozen histories, latent partitions, incident records and environment truth.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]} | {"route": route}


if __name__ == "__main__":
    m.io.save(m.file(9396, "data"), *report())
