"""R6546. Online independent changepoint filtering using only purchased replies."""

import numpy as np
import rtm_repair_drift_trust as trust

io = trust.io
PINS = trust.PINS
REG = "30e439f02bb9c40b8fe16e1fe6a393aeb02faebd"
DEST = trust.data.file(6546, "belief")
GRID = (np.arange(20) + 0.5) / 20
START = (1 - GRID) ** 2
START /= START.sum()
RESET = 1 / 96


def filter_trace(selected, reply):
    if (
        selected.shape != reply.shape
        or not np.isin(selected, [-1, 0, 1]).all()
        or not np.isin(reply, [-1, 0, 1]).all()
        or not np.array_equal(selected < 0, reply < 0)
    ):
        raise ValueError("Invalid acquired trace")
    state = np.broadcast_to(START, (*selected.shape[:-1], 2, len(GRID)))
    means = np.empty((*selected.shape, 2))
    for i in range(selected.shape[-1]):
        state = state * (1 - RESET) + START * RESET
        means[..., i, :] = state @ GRID
        inspected = selected[..., i, None] == np.arange(2)
        likelihood = np.where(reply[..., i, None] == 1, GRID, 1 - GRID)
        state *= np.where(inspected[..., None], likelihood[..., None, :], 1.0)
        state /= state.sum(-1, keepdims=True)
    return means


def report():
    u = io.load(trust.DEST, PINS[6536])
    p = filter_trace(u["selected"], u["reply"])
    w = trust.correction(u, p)
    seen = u["selected"][..., None] == np.arange(2)
    np.testing.assert_array_equal(w[seen], u["weight"][:, 0][seen])
    return {
        "run": 6546,
        "registration": REG,
        "sources": [PINS[6536]],
        "reset": RESET,
        "layout": "Pre-inspection predicted flip probability, per model, scenario, population, path, request and source. Apply immediate correction on the same observations as R6536. Weights have one rule axis.",
    }, {"prior": p, "weight": w[:, None], "grid": GRID, "start": START}


if __name__ == "__main__":
    io.save(DEST, *report())
