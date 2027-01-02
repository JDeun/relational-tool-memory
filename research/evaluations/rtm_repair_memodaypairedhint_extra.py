"""R8956. Lock the prior trust evidence, randomize the seven measured routes."""

import numpy as np
import rtm_repair_memodaypairedhint_data as data


def report():
    from rtm_repair_memodaynewexit_data import read as previous

    ep = previous(8949)
    rng = np.random.default_rng(895501)
    return {
        "run": 8956,
        "registration": data.REG,
        "sources": [data.PINS[8949]],
        "seed": 895501,
        "layout": "R8949 choices and weights, eight ordered blocks.",
    }, {k: ep[k] for k in ("weight", "choice")} | {
        "order": np.stack([rng.permutation(7) for _ in range(8)])
    }


if __name__ == "__main__":
    data.io.save(data.file(8956, "extra"), *report())
