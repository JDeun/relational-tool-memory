"""R6404. Isolate source quality after the same audit-informed experiment."""

import numpy as np
import rtm_repair_focus_score as score
from rtm_repair_transfer_trust import split

io = score.io
PINS = score.PINS
DEST = score.data.file(6404, "trust")


def report():
    c, z, b, v, _, p, _ = score.inputs()
    raw = io.load(score.DEST, PINS[6402])
    w = split(z)
    k = z["context"][:, 4]
    result = []
    probs = []
    for mass in w:
        values = []
        prob = []
        for j in range(5):
            selected = mass * (k[:, None] == j)
            values.append(
                score.aggregate(c, z, b, v, selected, raw["payoff"], p["part"])
            )
            prob.append(selected.sum() / mass.sum())
        result.append(np.stack(values, 3))
        probs.append(prob)
    by_count = np.stack(result, 3)
    conditional = np.einsum("msarjhk,rj->msarhk", by_count, np.array(probs))
    np.testing.assert_allclose(
        conditional.mean(3), raw["rate"][:, :, :, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        by_count[:, :, 0, :, 2], by_count[:, :, 16, :, 2], rtol=0, atol=1e-12
    )
    return {
        "run": 6404,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6376, 6378, 6380, 6383, 6400, 6402)],
        "layout": "Post-write choices split by true reliability then number of successful audits. Same action shared, varying receipt integration only. Conditional integrates the count.",
    }, {"byCount": by_count, "conditional": conditional, "prob": np.array(probs)}


if __name__ == "__main__":
    io.save(DEST, *report())
