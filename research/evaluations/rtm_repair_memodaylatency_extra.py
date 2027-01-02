"""R8578. Extract only parameters and normalization data from seed 851811."""

import numpy as np
import rtm_repair_memodaylatency_data as data


def report():
    out = {}
    for j, name in enumerate(data.MODELS):
        src = data.prior.read(8572 + j)
        weights = {
            "linear": src["s0_linearF_v"],
            "center": src["finalMean"],
            "rank": src["learned"][0, 0],
            "internal": src["s0_internal_v"],
            "orientation": np.asarray(src["orientation"][0]),
        }
        if weights["orientation"].item() not in (-1, 1):
            raise ValueError("Missing training orientation")
        out.update({name + "_" + k: v for k, v in weights.items()})
    return {
        "run": 8578,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8572, 8573, 8577)],
        "seed": data.prior.SEEDS[0],
        "layout": "First training seed only. No labels, test representations or predictions.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8578, "extra"), *report())
