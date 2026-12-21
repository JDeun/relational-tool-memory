"""R6523. Rebuild signed rewards from both directions and library outputs."""

import json

import numpy as np
import rtm_repair_equivariant_score as score
from test_repair_ordered_reference import reference

PINS = score.PINS
io = score.io
DEST = score.data.file(6523, "verify")


def report():
    a, z, choices, c = score.inputs()
    source = score.sample.source
    old = io.load(source.previous.score.prior.DEST, PINS[6402])
    raw = io.load(source.DEST, PINS[6441])
    mass = raw["cases"][np.arange(2)[:, None, None, None], z["eval"]]
    means = 2 * mass[..., 0] / mass.sum(-1) - 1
    np.testing.assert_allclose(means, c, rtol=0, atol=1e-12)
    y = io.load(score.DEST, PINS[6520])
    t = np.zeros(48, int)
    t[y["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(t, y["topic"])
    alternate = reference(choices, t, a["family"], old["point"], means)
    error = abs(y["rate"] - alternate)
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    ok = io.load(score.data.file(6522, "audit"), PINS[6522])
    if (ok["check"][..., 0] != 24).any():
        raise ValueError("Insufficient full runs")
    fitted = io.load(score.policy.routed.data.file(6465, "probe"), PINS[6465])
    cost = []
    for j, name in enumerate(score.policy.MODELS):
        meta = json.loads(score.data.file(6517 + j, "apply-" + name).read_text())
        actual = meta["cost"]
        shape = len(fitted["coef_" + name])
        if actual["probeMAC"] != shape - 1 or actual["probeParams"] != shape:
            raise ValueError("Missing projection cost")
        cost.append(
            [
                actual[k]
                for k in (
                    "internalMAC",
                    "tanhMAC",
                    "linearMAC",
                    "probeMAC",
                    "internalParams",
                    "externalParams",
                    "probeParams",
                )
            ]
        )
    return {
        "run": 6523,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [
            PINS[n]
            for n in (6402, 6441, 6465, 6513, 6516, 6517, 6518, 6519, 6520, 6522)
        ],
        "layout": "Absolute difference from explicit choice outcomes using the library reward table. Cost columns by model: internal, tanh, linear and projection MACs then internal, tanh and projection parameters. Add the projection only to methods using the relevance feature.",
    }, {
        "error": error,
        "cost": np.array(cost),
        "accept": np.array([y["candidate"], y["adopt"]]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
