"""R8751. Paired template effects of symmetric cache readout."""

import numpy as np
import rtm_repair_memodaydifference_data as data
from rtm_repair_memodaydifference_stats import effects


def report():
    pred = data.read(8750)["pred"]
    obs, ep, truth = map(data.prior.read, (8743, 8744, 8748))
    rows = [effects(x, obs["future"], ep["choice"], truth["target"]) for x in pred]
    return {
        "run": 8751,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8743, 8744, 8748, 8750)],
        "arms": data.ARMS,
        "seed": 875001,
        "layout": "Model by full or unordered pair. Paired changes vs plain copy: pooled, joint and truth. Template resampling with 4096 draws.",
    }, {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8751, "score"), *report())
