"""R7260. Recount half-points and probability masses for all 243 controls."""

import numpy as np
import rtm_repair_shiftbound_score as score
from rtm_repair_routelimit_check import _weights

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7260, "verify")


def _compare(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("Different saved fields")
    for key, x in expected.items():
        y = np.asarray(actual[key])
        if y.shape != x.shape or not np.allclose(y, x, atol=1e-12, rtol=0):
            raise ValueError(f"Changed {key}")


def audit(index, bank, state, mass, passed, frozen):
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or bank.shape != (2, 4, 395, 128)
        or not np.isin(bank, (-1, 0, 1)).all()
        or not np.array_equal(bank[:, :, 13], bank[:, :, 68])
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid routing, reader bank, bypass or physical checks")

    # R7245 sums the zeroth and first moments of the conditional calibration
    # law. Each weight is for one half-point, so the total here is 1/2.
    weights = _weights(index, state, mass)
    internal = bank[:, :, [13, 45, 46, 150]].astype(np.int8)
    # Flattened grid columns for (0,0), (g,0), (g,g) at g=1 and g=2.
    external = np.stack(
        [bank[m][:, ids] for m, ids in enumerate(((68, 86, 88), (68, 95, 98)))]
    )
    _compare(
        frozen,
        {
            "diff": (internal[:, :, :3] - external).swapaxes(2, 3),
            "added": (internal[:, :, 3:4] - bank[:, :, 152:]).swapaxes(2, 3),
            "weight": 2 * weights,
        },
    )

    truth = np.where(index[:, 2] == 0, 1, -1)

    def points(votes):
        return 2 * (votes == truth) + (votes == 0)

    original = (points(internal[:, :, :3]) - points(external)).max(axis=2)
    new = points(internal[:, :, 3])

    def summarize(peak):
        return np.stack((peak[:, 0].sum(-1) / 256, (peak * weights).sum((1, 2))))

    previous = summarize(original)
    bounds = np.empty((2, 2, 243))
    for j in range(243):
        fourth = new - points(bank[:, :, 152 + j])
        bounds[:, :, j] = summarize(np.where(fourth > original, fourth, original))
    upper = np.min(bounds, axis=2)
    first = np.empty((2, 2), dtype=int)
    for i, m in np.ndindex(2, 2):
        first[i, m] = np.flatnonzero(bounds[i, m] - upper[i, m] <= 1e-12)[0]
    if (upper < previous - 1e-12).any():
        raise ValueError("Adding a selectable action lowered the bound")
    return {
        "previous": previous,
        "bounds": bounds,
        "upper": upper,
        "argmin": first,
        "below": (0.01 - upper > 1e-12) & passed,
        "passed": passed,
    }


def report():
    inputs = p.inputs()
    passed = io.load(p.src.file(7257, "verify"), PINS[7257])["passed"]
    frozen = io.load(p.DEST, PINS[7258])
    expected = audit(*inputs, passed, frozen)
    _compare(io.load(score.DEST, PINS[7259]), expected)
    return {
        "run": 7260,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7257, 7258, 7259)],
        "layout": "Independent calibration weights, matched vote differences and all 243 half-point bounds. A high ceiling does not establish an achievable gain.",
    }, expected


if __name__ == "__main__":
    io.save(DEST, *report())
