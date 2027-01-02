"""R6670. Repeat the fixed-threshold comparison after deleting each wording pair."""

import numpy as np
import rtm_repair_orderprobe_expanded as wide

data = wide.data
io = data.io
PINS = data.PINS
DEST = data.file(6670, "leave")


def report():
    z = io.load(wide.f.grid.DEST, PINS[6663])
    scaled = io.load(wide.sweep.DEST, PINS[6668])
    fixed = io.load(
        DEST.parent / "rtm-autoresearch-6666-prefix-repair-orderprobe-exposure.json",
        PINS[6666],
    )
    add = np.concatenate(
        [
            np.take(z["by"], wide.f.grid.DIRECT, axis=4),
            scaled["by"].reshape(2, 2, 4, 2, 82, 12, 2),
        ],
        axis=4,
    )
    add = add * z["enable"][:, None, None, None, None, 0]
    omit = (add.sum(-2, keepdims=True) - add) * 12 / 11
    target = fixed["leave"]
    cert = np.empty((*target.shape[:-1], 7))
    for idx in np.ndindex(target.shape[:-1]):
        menu = omit[idx[:-1]][:, idx[-1]]
        cert[idx] = wide.solve(menu, target[idx][-1])
    return {
        "run": 6670,
        "registration": wide.sweep.REG,
        "sources": [PINS[n] for n in (6663, 6666, 6668)],
        "layout": "Compare gains over off. Remove one wording pair with its four ticket bodies and recompute the best mixture under the internal loss on remaining tickets. Fixed zero threshold. Original observation traces unchanged.",
    }, {"gap": target[..., 0] - cert[..., 0], "target": target, "certificate": cert}


if __name__ == "__main__":
    io.save(DEST, *report())
