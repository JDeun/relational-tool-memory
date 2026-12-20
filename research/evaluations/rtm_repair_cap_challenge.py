"""R6235. Shift the onset and return without reopening the fixed search."""

import numpy as np
import rtm_repair_cap_select as select

grid = select.grid
io = grid.io
PINS = grid.PINS
DEST = grid.data.file(6235, "cap-challenge")
FROZEN = "fc17d1e38a4d9812a739945033d61769084a3988"
WINDOWS = ((8, 32), (24, 52))
MODES = ("pick", "original", "shared", "slowShared")


def shift(params, lo, hi):
    world = (
        np.broadcast_to(params[:, 1, None, None], (len(params), 64, 3))
        .astype(np.int8)
        .copy()
    )
    for i, (tool, _, _) in enumerate(params):
        if tool >= 0:
            world[i, lo:hi, tool] = 1 - world[i, lo:hi, tool]
    return world


def report():
    pick = io.load(select.DEST, PINS[6234])["selected"]
    x, z = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6226, grid.kernel.policy), (6227, grid.kernel.actions))
    ]
    h, b = pick
    out = {
        "world": np.stack([shift(z["params"], lo, hi) for lo, hi in WINDOWS]),
        "inspect": z["inspect"],
        "params": z["params"],
        "pick": pick,
    }
    for pre in grid.data.COHORTS:
        out[pre + "_kernel"] = grid.bounded(grid.matrices(z, x, pre, h), int(b))
    return {
        "run": 6235,
        "registration": grid.REG,
        "selection": FROZEN,
        "sources": [PINS[n] for n in (6234, 6226, 6227)],
        "windows": WINDOWS,
        "modes": MODES,
        "layout": "New schedules by window, scenario, cycle, tool. First and last indices are zero-based half-open. Tool kernels use the locked search result.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
