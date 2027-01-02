"""R8914. Fix pre-query trust weights, timed orders and the numeric reader."""

import numpy as np
import rtm_repair_memodaycentered_data as center
import rtm_repair_memodayridgegate_data as calibration
import rtm_repair_memodaythin_data as data
from rtm_repair_memodaynotice_extra import route
from rtm_repair_memodayridgegate_fit import group


def report():
    obs = data.read(8913)
    ids = group(obs)
    rng = np.random.default_rng(891306)
    return {
        "run": 8914,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8870, 8880, 8913)],
        "seed": 891306,
        "layout": "Per-policy direction and reliability. Eight consecutive groups of four bilingual-indexed task pairs. Each group uses a random permutation of the seven methods.",
    }, {
        "choice": route(obs["histories"], obs["calls"], obs["probe"]),
        "group": ids,
        "weight": calibration.read(8880)["weight"][ids],
        "order": np.stack([rng.permutation(7) for _ in range(8)]),
        "threshold": center.read(8870)["median"][:, :, :, 0],
    }


if __name__ == "__main__":
    data.io.save(data.file(8914, "extra"), *report())
