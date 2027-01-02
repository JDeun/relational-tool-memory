"""R9008. Freeze the protected learned and three-hypothesis routing policies."""

import numpy as np
import rtm_repair_memodaypacked_data as data
from rtm_repair_memodaypriority_data import read as prior
from rtm_repair_memodaypriority_fit import features, signals
from rtm_repair_memodayvetopeer_policy import controls


def compute(obs, params):
    a = obs["actions"]
    y = obs["observed"]
    h, v = signals(obs["history"][None], a, y[None])
    x = features(h, v)
    x[..., 1] *= v == 0
    p = 1 / (1 + np.exp(-(x @ params)))
    # Use only the common mixture, independent of the evaluation reliability.
    direct = controls(h[0], a, y, 0.9)[:, 0]
    np.testing.assert_array_equal(p[0] > 0.5 + 1e-12, direct > 0.5 + 1e-12)
    rng = np.random.default_rng(900705)
    order = np.stack([rng.permutation(2) for _ in range(5)])
    rng = np.random.default_rng(900706)
    return {
        "prob": np.stack([p[0], direct]).reshape(2, 4, 64),
        "setupOrder": order,
        "order": np.stack([rng.permutation(6) for _ in range(32)]),
    }


def report():
    return {
        "run": 9008,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8999, 9007)],
        "seeds": [900705, 900706],
        "layout": "Protected and analytic source probabilities. Setup repetitions and request paths have independent order.",
    }, compute(data.read(9007), prior(8999)["params"])


if __name__ == "__main__":
    data.io.save(data.file(9008, "extra"), *report())
