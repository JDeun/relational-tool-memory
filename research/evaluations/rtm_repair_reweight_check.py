"""R6424. Verify ticket averages and enumerate tool multiplicities independently."""

from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np
import rtm_repair_reweight_cluster as cluster

score = cluster.score
io = score.io
PINS = score.PINS
DEST = score.data.file(6424, "check")


def quantiles(tool):
    composition = np.array(
        [
            np.bincount(r, minlength=6)
            for r in combinations_with_replacement(range(6), 6)
        ]
    )
    mass = np.array(
        [factorial(6) // prod(factorial(int(n)) for n in row) for row in composition]
    )
    if len(mass) != 462 or mass.sum() != 6**6:
        raise ArithmeticError("Missing tool combination")
    values = tool @ composition.T / 6
    ordered = np.sort(np.repeat(values, mass, axis=-1), axis=-1)
    out = []
    for q in (0.025, 0.975):
        x = q * (mass.sum() - 1)
        lo = int(x)
        out.append(ordered[..., lo] * (1 - (x - lo)) + ordered[..., lo + 1] * (x - lo))
    return np.stack(out, -1)


def report():
    inputs = [
        io.load(p, PINS[n]) for n, p in [(6419, score.DEST), (6422, cluster.split.DEST)]
    ]
    data = io.load(cluster.DEST, PINS[6423])
    rates = np.stack([a["rate"][:, :, :, 1].mean((1, 3)) for a in inputs], 1)
    error = abs(data["values"].mean(-1) - rates)
    quant = abs(data["bounds"] - quantiles(data["tool"]))
    for values in (error, quant):
        np.testing.assert_allclose(values, 0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        data["language"].mean(-1), data["tool"].mean(-1), rtol=0, atol=1e-12
    )
    omit = np.stack(
        [np.delete(data["tool"], i, axis=-1).mean(-1) for i in range(6)], -1
    )
    np.testing.assert_allclose(omit, data["omit"], rtol=0, atol=1e-12)
    return {
        "run": 6424,
        "registration": cluster.REG,
        "sources": [PINS[n] for n in (6419, 6422, 6423)],
        "layout": "Errors against ticket means and independent multiplicity-weighted enumeration.",
    }, {"error": error, "quantile": quant}


if __name__ == "__main__":
    io.save(DEST, *report())
