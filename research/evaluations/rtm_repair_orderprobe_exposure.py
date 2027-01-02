"""R6666. Sensitivity to single wording and tool pairs, with the gate fixed."""

import numpy as np
import rtm_repair_orderprobe_grid as grid

data = grid.data
PINS = data.PINS
io = data.io
DEST = data.file(6666, "exposure")


def report():
    u = io.load(grid.DEST, PINS[6663])
    active = u["enable"][:, 0]
    contribution = u["by"][..., grid.MAIN, :, :] * active[:, None, None, None, :, :]
    total = contribution.sum(-2)
    np.testing.assert_allclose(
        total[..., 0] + u["base"], u["point"][..., grid.MAIN, 0, 0], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        total[..., 1], u["point"][..., grid.MAIN, 0, 1], atol=1e-12, rtol=0
    )
    leave = (total[..., None, :] - contribution) * 12 / 11
    return {
        "run": 6666,
        "registration": grid.REG,
        "sources": [PINS[6663]],
        "layout": "Counts of activated action and literal wordings among 12 pairs, each paired with one tool per language. Additive reward gain over the same disabled answers and literal damage. Leave out one equally frequent pair at a time, keeping the realized trace. No new training or simulated outcomes.",
    }, {
        "active": active,
        "count": active.sum(1),
        "contribution": contribution,
        "leave": leave,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
