"""R7560. Replicate R7542 on another panel with the old feedback weights."""

import numpy as np
import rtm_repair_memocenter_policy as source
import rtm_repair_memoskip_policy as trial
from rtm_repair_memopriority_policy import rerun

src, io, PINS = source.src, source.io, source.PINS
REG = "5a6a024dc77b5d3efbbacc8f1ff3d261e7707d0b"
# R7542 only uses the first seven paths. Its selector takes the cosine at 6.
ORDER = (6, 0, 1, 2, 3, 4, 7, 8, 9)
READERS = np.asarray(source.METHODS)[list(ORDER[:7])]


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoskiptest-{label}.json"


DEST = file(7560, "policy")


def actions(x):
    if not np.array_equal(x["methods"], source.METHODS) or not np.array_equal(
        x["states"], source.STATES
    ):
        raise ValueError("Incompatible transfer panel")
    # Map positions to the original seven-reader interface, restoring actual
    # names in every saved result. R7542 uses only margins and signs.
    inputs = {k: x[k][..., ORDER] for k in ("margin", "paths")}
    z = trial.actions(dict(**inputs, methods=trial.METHODS, states=source.STATES))
    return dict(z, readers=READERS.copy())


def report():
    d = io.load(src.DEST, PINS[7551])
    table = rerun()
    if not np.array_equal(table, d["runs"][:, :2]):
        raise ValueError("Unexpected responses")
    x = io.load(source.DEST, PINS[7554])
    return {
        "run": 7560,
        "registration": REG,
        "sources": [PINS[7551], PINS[7554]],
        "layout": "R7542 selector. Reader order is frozen feedback from R7537/38, centered feedback, vector, external, direct, disabled, cosine.",
    }, {**actions(x), "rerun": table}


if __name__ == "__main__":
    io.save(DEST, *report())
