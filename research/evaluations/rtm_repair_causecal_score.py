"""R7160. Evaluate transfer of the frozen count-to-persistence map."""

import numpy as np
import rtm_repair_causecal_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7160, "score")
LOCK = "c7a040a2e622f96cd10e54d05856b0583dbc3f9154ed584d4e93088fdc0be2d7"
COMMIT = "a78c5b6d840e4a02c93a225cf05f66e024d0a9c4"


def grade(mse, fixed):
    reference = mse[:, 0]
    ok = (fixed.mean() - reference.mean(-1) >= 0.01) & (
        reference[:, [0, 4]] < fixed[[0, 4]]
    ).all(-1)
    return np.r_[ok, reference[0].mean() - reference[1].mean() >= 0.01]


def evaluate(frozen):
    rates = p.event_rates(frozen["matches"])
    mass = p.binomial(rates)
    error = frozen["estimate"][:, None, None, :] - p.GRID[None, None, :, None]
    mse = (mass * error**2).sum(-1)
    classes = np.eye(5)[frozen["mode"]]
    confusion = np.einsum("mick,mkj->micj", mass, classes)
    fixed = (0.5 - p.GRID) ** 2
    return {
        "mass": mass,
        "mse": mse,
        "byTrue": confusion,
        "fixedMse": fixed,
        "accepted": grade(mse, fixed),
    }


def report():
    if PINS[7159] != LOCK:
        raise ValueError("Calibration changed")
    frozen = io.load(p.DEST, LOCK)
    return {
        "run": 7160,
        "registration": p.REG,
        "sources": [LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Mass by monitor, archive distribution, persistence and observed count. ByTrue gives the modal class distribution for each true persistence value. Accepted tests blind and trusted against the constant and trusted against blind on the primary prior.",
    }, evaluate(frozen)


if __name__ == "__main__":
    io.save(DEST, *report())
