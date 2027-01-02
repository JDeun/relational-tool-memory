"""R7500. Lock the joint calibration corners before reading the transfer scores."""

from itertools import product

import numpy as np
import rtm_repair_memoprior_policy as prior

io, PINS = prior.io, prior.PINS
REG = "a30aca6daec71e9161016088872424579a0bbf6e"
CORNERS = tuple(product((0, 1), repeat=4))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocouple-{label}.json"


DEST = file(7500, "policy")


def selection(a, b, c):
    if len(c) != 4 or not (0 <= a <= 1 and 0 <= b <= 1):
        raise ValueError("Invalid marginals or group size")
    mass = np.ones(1)
    for joint in c:
        if not max(0, a + b - 1) <= joint <= min(a, b):
            raise ValueError("Infeasible dependence")
        # Past error count minus check error count. Equal outcomes add zero.
        mass = np.convolve(mass, [b - joint, 1 - a - b + 2 * joint, a - joint])
    result = np.array(
        [
            [mass[5 - t : 4 + t].sum(), mass[: 5 - t].sum(), mass[4 + t :].sum()]
            for t in (2, 1)
        ]
    )
    np.testing.assert_allclose(result.sum(1), 1, rtol=0, atol=1e-13)
    return result


def policy(z):
    v = z["votes"]
    if (
        v.shape != (3, 32, 2, 2, 2, 2, 2, 2, 2, 3)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or not np.array_equal(v[..., 0, :, :, :], v[..., 1, ::-1, ::-1, :])
        or not np.array_equal(z["groups"], np.arange(32).reshape(4, 8).T)
        or not np.array_equal(z["rates"], prior.RATES)
    ):
        raise ValueError("Invalid evidence or world-dependent choice")
    return {
        "votes": v,
        "allocation": np.array(
            [
                [selection(a, b, np.asarray(ix) * min(a, b)) for ix in CORNERS]
                for a, b in prior.RATES
            ]
        ),
    }


def report():
    return {
        "run": 7500,
        "registration": REG,
        "sources": [PINS[7494]],
        "layout": "Per error regime, sixteen independent calibration endpoints, thresholds two then one. Actions both, past, check.",
    }, policy(io.load(prior.DEST, PINS[7494]))


if __name__ == "__main__":
    io.save(DEST, *report())
