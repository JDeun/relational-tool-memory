"""R6177. Apply the discovery, transfer, correction and distinct advantage criteria."""

import numpy as np
import rtm_repair_triplet_rewire as rewire

score = rewire.score
policy = rewire.policy
data = score.data
PINS = data.PINS
io = data.io
DEST = data.file(6177, "triplet-detail")


def controls(z, m):
    status = []
    for j, meta in enumerate(m["details"]):
        ok = [
            all(n >= 1 and err <= 0.001 for n, err in meta["live"]),
            z["general_flipCount"][j, 1] == 0 and z["general_maxLogit"][j, 1] <= 0.001,
        ]
        for pre, n in zip(policy.COHORTS, (384, 3072), strict=True):
            y = z[pre + "_logits"][j]
            h = z[pre + "_samples"][j]
            ok.append(
                meta[pre]["corrections"] == n
                and np.array_equal(y[0], y[-1])
                and np.array_equal(h[0], h[2])
            )
        status.append(ok)
    general = np.stack(
        [z["general_" + k] for k in ("count", "flipCount", "lostCount", "gainedCount")],
        1,
    )
    return np.array(status), general


def gates(avg, mass, paired, floor, ok):
    accuracy = avg[..., 0]
    cost = avg[..., -1]
    gain = accuracy[..., 0] - accuracy[..., [1, 3, 4, 5]].max(-1)
    diff = cost[..., 0] - floor[:, None, None]
    advantage = cost[..., 6:].min(-1) - cost[..., 0]
    per = np.stack(
        [mass[..., 0] >= 0.75 - 1e-12, gain >= 0.1 - 1e-12, diff <= 0.02 + 1e-12], -1
    )
    success = per.all((0, 3)) & (paired[..., 0] >= 0.9 - 1e-12) & ok.all(-1)
    return {
        "gain": gain,
        "gap": diff,
        "advantage": advantage,
        "rules": per,
        "success": success,
        "distinct": success & (advantage >= 0.005 - 1e-12).all(0),
    }


def report():
    z = io.load(score.DEST, PINS[6175])
    r = io.load(rewire.DEST, PINS[6176])
    v = [controls(*policy.fitted(i)) for i in range(2)]
    ok, general = [np.stack(x, axis=1) for x in zip(*v, strict=True)]
    return {
        "run": 6177,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6171, 6172, 6175, 6176)],
        "layout": "Gates by path count, seed, backbone: path mass, accuracy improvement and floor distance. Success by seed and backbone also requires paired reversals and all controls. Distinct adds both cohorts versus strongest external and direct. General: both correct, changed, lost, gained by base/off/forced.",
    }, {
        "controls": ok,
        "general": general,
        **gates(z["avg"], r["mass"], r["paired"], z["floor"], ok),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
