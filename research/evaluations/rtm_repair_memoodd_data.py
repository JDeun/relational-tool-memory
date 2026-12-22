"""R7632. Preselect four sign interventions and a balanced full-pass subset."""

import numpy as np
import rtm_repair_memojoin_data as prior

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "819bd8796caa6b71212769c4b7ea46ce62a96368"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoodd-{label}.json"


DEST = file(7632, "data")


def plan(rows):
    if not np.array_equal(rows, prior.ROWS):
        raise ValueError("Unknown ordering")
    i, l, a, b, rev = rows.T
    selected = (
        (i % 2 == 0)
        & (l == (i // 2) % 2)
        & (a == (i // 4) % 2)
        & (b == (i // 8) % 2)
        & (rev == (i // 16) % 2)
    )
    ix = np.flatnonzero(selected)
    if ix.shape != (16,):
        raise ValueError("Sixteen tasks required")
    return {
        "index": ix,
        "world": i[ix] // 2 % 4,
        "sign": np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]),
        "scale": np.array(0.05),
    }


def report():
    d = io.load(prior.DEST, PINS[7623])
    return {
        "run": 7632,
        "registration": REG,
        "sources": [PINS[7623]],
        "layout": "Two tasks per family for full forward checks. One sign pair per run on each, four signs per sample. Fixed RMS diagnostic.",
    }, plan(d["rows"])


if __name__ == "__main__":
    io.save(DEST, *report())
