"""R6857. One-probe decision bounds for a first, uniformly located reversal."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "a098b4948c0af39ca04be7681606b0c4d44bb805"
RHO = np.array([0, 10, 25, 50, 100])
SEEDS = (685701, 685702)
SIGNS = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-parity-{label}.json"


DEST = file(6857, "bound")


def bound(laws, rho):
    if (
        laws.shape[-1] != 4
        or np.any(laws < 0)
        or (laws.sum(-1) != 100).any()
        or rho.ndim != 1
        or (rho < 0).any()
        or (rho > 100).any()
    ):
        raise ValueError("Invalid law or hazard")
    p = laws / 100
    r = rho[:, None] / 100
    u = (p @ SIGNS)[..., None, :]
    v = u[..., ::-1]
    k = (p @ SIGNS.prod(-1))[..., None, None]
    # E[B 1(A=a)] is half the sum of the target mean and a times the product moment.
    constant = 0.5 + 0.5 * abs((1 - r) * v)
    best = 0.5 + 0.5 * np.maximum(abs((1 - r) * v), abs((1 - 2 * r) * k))
    # Conditional on a reversal, the observed bit is fair.
    detect = 0.5 + 0.5 * np.maximum(abs(1 - 2 * r), abs((1 - r) * u))
    told = 0.5 + 0.5 * ((1 - r) * np.maximum(abs(v), abs(k)) + r * abs(k))
    return {"best": best, "constant": constant, "detect": detect, "told": told}


def report():
    from rtm_repair_dualcheck_data import LAW

    laws = np.rint(LAW * 100).astype(int)
    values = bound(laws, RHO)
    np.testing.assert_array_equal(values["best"][:, :, 3], values["constant"][:, :, 3])
    return {
        "run": 6857,
        "registration": REG,
        "sources": [PINS[6851]],
        "layout": "Population optima by panel, law, reversal hazard and probe axis. Laws and hazards in integer percent. Best predicts the unobserved target with the probe. Constant ignores the reply. Detect classifies reversal. Told additionally observes the regime but not the flipped axis.",
    }, {"laws": laws, "rho": RHO, **values}


if __name__ == "__main__":
    io.save(DEST, *report())
