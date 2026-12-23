"""R8360. Allocate 64 checks and score the original seven states in both arms."""

import numpy as np
import rtm_repair_memostill_metrics as metrics
import rtm_repair_memostillbudget_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(8360, "score")
LOCK = "CHECK8359"
COMMIT = "LOCKHEAD"


def evaluate(a, z, j):
    """Choose the budget from the first response before scoring either path."""
    rows = np.arange(256)
    first = z["reply"]
    gap = a["gap"][j, rows, first]
    selected = metrics.selected(gap)
    keep = z["keep"]
    np.testing.assert_array_equal(keep.sum(axis=1), 7)

    def success(actions):
        return ((actions == z["target"][..., None]) | ~keep[..., None]).all(axis=1)

    one = success(a["one"][j, rows, first])
    # Evaluate both potential outcomes for repeated budget allocations.
    # A second answer affects only the two-check outcome.
    two = success(a["two"][j, rows, first, z["second"]])
    return {
        "selected": selected,
        "one": one,
        "two": two,
        **metrics.budget(gap, one, two, z["group"]),
    }


def report():
    if PINS.get(8359) != LOCK:
        raise ValueError("Missing frozen score gaps and answer paths")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    return {
        "run": 8360,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8354, 8359)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "All seven original unqueried rows must succeed. Allocate 64 extra answers by low hybrid, high hybrid, low hidden and low character gap.",
    }, p.stack([evaluate(a, z, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
