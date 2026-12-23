"""R8928. Fix pre-query trust weights, timed orders and the trust schedule."""

import numpy as np
import rtm_repair_memodayanchorread_data as data
import rtm_repair_memodayridgegate_data as calibration
from rtm_repair_memodaynotice_extra import route
from rtm_repair_memodayridgegate_fit import group


def report():
    obs = data.read(8927)
    ids = group(obs)
    rng = np.random.default_rng(892706)
    return {
        "run": 8928,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8880, 8927)],
        "seed": 892706,
        "layout": "Per-policy direction and reliability. Eight consecutive groups of four bilingual-indexed task pairs. Each group uses a random permutation of the seven methods.",
    }, {
        "choice": route(obs["histories"], obs["calls"], obs["probe"]),
        "group": ids,
        "weight": calibration.read(8880)["weight"][ids],
        "order": np.stack([rng.permutation(7) for _ in range(8)]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8928, "extra"), *report())
