"""R6236. Track cost and endpoint occupancy with earlier and later local changes."""

import numpy as np
import rtm_repair_cap_challenge as challenge

grid = challenge.grid
io = grid.io
PINS = grid.PINS
DEST = grid.data.file(6236, "cap-path")


def variants(a, r, pre):
    saved = r[pre + "_kernel"]
    return (
        (a[pre + "_kernel"], True),
        (saved[0], True),
        (saved[0], False),
        (saved[1], False),
    )


def report():
    a = io.load(challenge.DEST, PINS[6235])
    r = io.load(grid.kernel.DEST, PINS[6228])
    out = {}
    for pre in grid.data.COHORTS:
        for name, (kernel, local) in zip(
            challenge.MODES, variants(a, r, pre), strict=True
        ):
            values = []
            diagnostics = []
            for world in a["world"]:
                p, c, _ = grid.path.simulate(
                    kernel, r[pre + "_cost"], world, a["inspect"], local
                )
                u = p @ grid.kernel.GRID
                right = np.where(world == 0, u, 1 - u)
                extremes = p[..., 0] + p[..., -1]
                wrong = np.where(world == 0, p[..., 0], p[..., -1])
                diagnostics.append(np.stack([right, extremes, wrong], -1))
                values.append(c)
                if local:
                    for i, (tool, _, _) in enumerate(a["params"]):
                        if tool >= 0:
                            other = np.flatnonzero(np.arange(3) != tool)
                            for rows in (p, c):
                                np.testing.assert_allclose(
                                    rows[i, :, other],
                                    rows[i % 8, :, other],
                                    atol=1e-11,
                                    rtol=0,
                                )
            out[pre + "_" + name + "_cost"] = np.stack(values)
            out[pre + "_" + name + "_state"] = np.stack(diagnostics)
    return {
        "run": 6236,
        "registration": grid.REG,
        "selection": challenge.FROZEN,
        "sources": [PINS[6235], PINS[6228]],
        "layout": "Window, scenario, cycle, tool, then seed, model and reader for costs. State diagnostics are expected probability assigned to the true direction, mass at either endpoint, mass trapped at the wrong endpoint.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
