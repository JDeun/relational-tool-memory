"""R8345. Score a fixed budget of second confirmations on both evaluation masks."""

import numpy as np
import rtm_repair_memotwinextra_policy as p
from rtm_repair_memotwinextra_metrics import metrics, select

h, io, PINS = p.h, p.io, p.PINS
DEST = p.file(8345, "score")
LOCK = "435b10de3afc3f82e31f09e2e37c64b23f89fe353925374c143337e8335d4a41"
COMMIT = "ff887c3b455bb630ef79dc37077ef2268d9ca0a8"


def evaluate(a, z, j):
    """Select the extra checks from first-answer evidence only."""
    i = np.arange(128)
    first = z["reply"]
    margin = a["margin"][j, i, first]
    selected = select(margin)
    one = a["one"][j, i, first]
    # The two-response outcomes are potential outcomes for reassignment
    # within bootstrap draws. Only assigned copies use them in each total.
    two = a["two"][j, i, first, z["second"]]

    def wins(predicted, mask):
        return ((predicted == z["target"][..., None]) | ~mask[..., None]).all(axis=1)

    initial = wins(one, z["keep"])
    extra = wins(two, z["remain"])
    fixed = wins(two, z["keep"])
    stats = metrics(margin, initial, extra, z["group"])
    same_rows = metrics(margin, initial, fixed, z["group"])
    return {
        "selected": selected,
        "one": initial,
        "two": extra,
        **stats,
        **{"fixed" + key.capitalize(): value for key, value in same_rows.items()},
    }


def report():
    if PINS.get(8344) != LOCK:
        raise ValueError("Missing frozen allocations")
    a = io.load(p.DEST, LOCK)
    z = io.load(h.p.file(8336, "score"), PINS[8336])
    return {
        "run": 8345,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8336, 8344)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Per model, allocate 32 extra checks by first-reply gaps. One and two require seven and six unqueried rows. Fixed metrics retain the original seven rows.",
    }, h.stack([evaluate(a, z, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
