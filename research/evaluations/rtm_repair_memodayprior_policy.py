"""R8674. Choose at most two records to confirm before the service is called."""

import numpy as np
import rtm_repair_memodayprior_data as data
from rtm_repair_memodayhazard_policy import _first_two
from rtm_repair_memodayprior_service import generate


def select(public):
    k = public["repairs"].sum(-1)
    same_status = public["current"] == public["prior"]
    equal = same_status[..., 0] == same_status[..., 1]
    threshold = (k + 1) / 18 > 0.2
    uniform = np.random.default_rng(867403).random(k.shape)
    return np.stack(
        [
            _first_two(-k - 17 * equal, threshold),
            _first_two(-k, threshold),
            np.zeros_like(equal),
            _first_two(uniform, np.ones_like(equal)),
            _first_two(uniform, equal),
        ]
    )


def report():
    public, _ = generate()
    return {
        "run": 8674,
        "registration": data.REG,
        "sources": [data.PINS[8667]],
        "seeds": [867401, 867402, 867403],
        "arms": data.ARMS[:5],
        "layout": "Visible noisy receipt, current flags and sixteen prior correction indicators only. No intervention response or current delivery target.",
    }, {**public, "mask": select(public)}


if __name__ == "__main__":
    data.io.save(data.file(8674, "policy"), *report())
