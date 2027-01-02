"""R8942. Match old choices, shuffle the cost measurements within blocks."""

import numpy as np
import rtm_repair_memodaybudgetexit_data as data


def report():
    from rtm_repair_memodayanchorread_data import read as previous

    rng = np.random.default_rng(894101)
    ep = previous(8928)
    return {
        "run": 8942,
        "registration": data.REG,
        "sources": [data.PINS[8928]],
        "seed": 894101,
        "layout": "Same history as R8928. Independent order of five arms in each of eight blocks.",
    }, {k: ep[k] for k in ("choice", "weight")} | {
        "order": np.stack([rng.permutation(5) for _ in range(8)])
    }


if __name__ == "__main__":
    data.io.save(data.file(8942, "extra"), *report())
