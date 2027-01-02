"""R9049. Apply frozen estimates to the same two previously unobserved responses."""

import numpy as np
import rtm_repair_memodaysignreset_data as data
from rtm_repair_memodaysignshift_policy import decide


def report():
    matrix = data.read(9048)["matrix"]
    obs = data.read(9047)
    d, a, y = (obs["test_" + key] for key in ("d", "a", "y"))
    pred = np.stack(
        [
            [decide(matrix[r, j], d[r, j], a[r, j], y[r, j]) for j in range(48)]
            for r in range(4)
        ]
    )
    return {
        "run": 9049,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9047, 9048)],
        "arms": data.ARMS,
        "layout": "Fixed predictions of eight group faults from two controls per episode in each of 128 previously unseen paired worlds per graph.",
    }, {"pred": pred, "matrix": matrix}


if __name__ == "__main__":
    data.io.save(data.file(9049, "policy"), *report())
