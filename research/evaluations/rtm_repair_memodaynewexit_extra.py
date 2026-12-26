"""R8949. Use the old history rule without reading test reports."""

import numpy as np
import rtm_repair_memodaynewexit_data as data
from rtm_repair_memodaynotice_extra import route
from rtm_repair_memodayridgegate_fit import group


def report():
    from rtm_repair_memodayridgegate_data import read as calibration

    obs = data.read(8948)
    ids = group(obs)
    rng = np.random.default_rng(894806)
    return {
        "run": 8949,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8880, 8948)],
        "seed": 894806,
        "layout": "Frozen confidence levels and routing rule. Independent permutations of five paths within each block.",
    }, {
        "choice": route(obs["histories"], obs["calls"], obs["probe"]),
        "group": ids,
        "weight": calibration(8880)["weight"][ids],
        "order": np.stack([rng.permutation(5) for _ in range(8)]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8949, "extra"), *report())
