"""R8888. Commit method order without any source observations."""

import numpy as np
import rtm_repair_memodayblankreport_data as data


def report():
    rng = np.random.default_rng(888701)
    return {
        "run": 8888,
        "registration": data.REG,
        "sources": [],
        "seed": 888701,
        "layout": "Six neutral conditions in random order per eight policies.",
    }, {"order": np.stack([rng.permutation(6) for _ in range(8)])}


if __name__ == "__main__":
    data.io.save(data.file(8888, "extra"), *report())
