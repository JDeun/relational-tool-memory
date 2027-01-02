"""R8717. Recompute six readers on the A-only correction for the same observations."""

import numpy as np
import rtm_repair_memodayattribution_data as data
from rtm_repair_memodaycoflip_observe import panels
from rtm_repair_memodaytwin_observe import apply


def report():
    x, obs = data.co.read(8713), data.co.read(8714)
    ep, lock = data.prior.read(8703), data.prior.read(8706)
    signs = panels(x, ep, obs["observed"])
    both = obs["prediction"][:, :, data.INDEX]
    sole = signs.copy()
    sole[0] = sole[1]
    rows = []
    for i in range(2):
        raw = data.prior.read(8704 + i)
        old = apply(x, ep, raw, lock, i, sole)
        rows.append(old[:, data.INDEX])
    old = np.stack(rows)
    np.testing.assert_array_equal(old[:, :, 0], obs["prediction"][:, :, 1])
    common = signs[0, ..., 0] == signs[0, ..., 1]
    day = np.where(
        signs[0, ..., 0] > 0, ep["dates"][:, 0, None], ep["dates"][:, 1, None]
    )
    skipped = np.where(common, day, both)
    target = data.co.read(8715)["target"][data.prior.permutation()]
    fixed = (both == target) & (old != target)
    broken = (both != target) & (old == target)
    return {
        "run": 8717,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8704, 8705, 8706, 8713, 8714, 8715)],
        "arms": data.ARMS,
        "layout": "Existing joint decisions vs A-only under every reader. Shared-sign routing is a simulated output only, no benchmark.",
    }, {
        "sole": old,
        "fixed": fixed.sum((-3, -2, -1)),
        "broken": broken.sum((-3, -2, -1)),
        "agreed": common,
        "skipChanges": (skipped != both).sum((-3, -2, -1)),
    }


if __name__ == "__main__":
    data.io.save(data.file(8717, "policy"), *report())
