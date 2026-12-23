"""R8874. Apply old thresholds, schedule five methods and commit observed decisions."""

import numpy as np
import rtm_repair_memodaybulletin_data as data
import rtm_repair_memodaycentered_data as centered
from rtm_repair_memodaynotice_extra import route


def report():
    obs = data.read(8873)
    rng = np.random.default_rng(887306)
    return {
        "run": 8874,
        "registration": data.REG,
        "sources": [data.PINS[8873], data.PINS[8870]],
        "seeds": [887306],
        "layout": "Choice fixed as R8854. R8870 median by model, target domain (manufacturing, arts), language, method. Five timed methods per eight policies.",
    }, {
        "choice": route(obs["histories"], obs["calls"], obs["probe"]),
        "order": np.stack([rng.permutation(5) for _ in range(8)]),
        "median": centered.read(8870)["median"],
    }


if __name__ == "__main__":
    data.io.save(data.file(8874, "extra"), *report())
