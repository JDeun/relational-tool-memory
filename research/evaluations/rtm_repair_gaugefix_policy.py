"""R7090. One independent diagnostic in addition to both past replays."""

import numpy as np
import rtm_repair_streamcheck_policy as probe
import rtm_repair_unique_data as prev

REG = "1d591482e3796d58d2967172a59d530d30bfa175"
io, PINS = prev.io, prev.PINS
STRATEGIES = ("priorOnly", "independentDiagnostic")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-gaugefix-{label}.json"


DEST = file(7090, "policy")


def plan(observed, diagnosis):
    if observed.shape != (8, 4, 2, 2) or diagnosis.shape != (8, 2, 2):
        raise ValueError("Missing observations")
    if not (np.isin(observed, (-1, 1)).all() and np.isin(diagnosis, (-1, 1)).all()):
        raise ValueError("Only binary responses")
    grid = np.empty((8, 2, 4, 2, 2, 2, 2, 3), np.int8)
    for g, a, f, i, j, k in np.ndindex(*grid.shape[:6]):
        past = observed[g, f]
        signal = np.array([1, past[i, 0], past[j, 1]])
        grid[g, a, f, i, j, k, 0] = (1 - 2 * a) * signal
        grid[g, a, f, i, j, k, 1] = diagnosis[g, k, 0] * signal
    return grid


def report():
    evidence = io.load(probe.DEST, PINS[7087])
    decisions = plan(evidence["observed"], evidence["diagnosis"])
    return {
        "run": 7090,
        "registration": REG,
        "sources": [PINS[i] for i in (7084, 7087)],
        "strategies": STRATEGIES,
        "layout": "Two history probe replies and one independent diagnostic. The first arm withholds only the diagnostic orientation. Plan by group, prior, original signs, three observed positions, strategy, then orientation and two label corrections.",
    }, {"plan": decisions, "calls": np.array([3, 3])}


if __name__ == "__main__":
    io.save(DEST, *report())
