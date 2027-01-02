"""R6599. Frozen writes under delayed directional feedback and independent replacement."""

import numpy as np
import rtm_repair_replica_score as score

policy = score.policy
PINS = score.PINS
io = score.io
DEST = score.data.file(6599, "transfer")


def report():
    y = io.load(score.DEST, PINS[6596])
    u = io.load(policy.DEST, PINS[6595])
    z = io.load(policy.stream.DEST, PINS[6590])
    choices = u["choice"][..., 5:, :, :, :]
    edge = y["edge"][5:]
    free = ~z["offered"][5:]
    if not np.all(free.reshape(*free.shape[:-1], 3, 240).sum(-1) == 120):
        raise ValueError("Unbalanced phases")
    rows = []
    for mask in (free, ~free):
        gain = (0.21375 * choices) * (edge * mask)
        rows.append(0.61375 + gain.reshape(*gain.shape[:-1], 3, 240).sum(-1) / 120)
    phases = np.stack(rows)
    path = phases.mean(-1)
    np.testing.assert_allclose(
        path.mean(0), y["path"][..., 5:, :, :], rtol=0, atol=1e-12
    )
    r = path[0].mean(-1)
    main = r[:, :, policy.MAIN, 0]
    bounds = np.stack(
        [
            r[:, :, policy.MAIN, 1],
            r[:, :, 0, 0],
            r[:, :, policy.MAIN, score.ROUTE],
            r[:, :, :, policy.EXT].max((2, 3)),
            r[:, :, :, policy.MATCH].max((2, 3)),
        ],
        -1,
    )
    return {
        "run": 6599,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6590, 6595, 6596)],
        "comparators": ["off", "separate", "routeHalf", "bestDirect", "bestFixed"],
        "layout": "Phase by inspection status (free first), model, seed, write, reader, scenario FRF or RFR, population, trajectory and phase. Replies come after the current decision. Gap on unpaid opportunities in the two exploratory transfer conditions.",
    }, {"phase": phases, "path": path, "rate": r, "gap": main[..., None] - bounds}


if __name__ == "__main__":
    io.save(DEST, *report())
