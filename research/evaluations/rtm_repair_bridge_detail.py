"""R6154. Case strata, changed evidence, recovery and interference."""

import numpy as np
import rtm_repair_bridge_score as score

policy = score.policy
data = score.data
N = score.N
io = score.io
PINS = score.PINS
DEST = data.file(6154, "bridge-detail")


def margin(logits):
    x = logits[..., 0] - logits[..., 1]
    return (x[..., 0] - x[..., 1]) / 2


def controls(i):
    z, m = policy.fitted(i)
    clean, damaged, restored = margin(z["logits"][[0, 4, 5]])
    ok = [
        np.array_equal(z["states"][0], z["states"][2]),
        np.array_equal(clean, restored),
        max(x[1] for x in m["live"]) <= 1e-3 and min(x[0] for x in m["live"]) >= 1,
        z["general_flipCount"][1] == 0 and z["general_maxLogit"][1] <= 1e-3,
    ]
    general = np.stack(
        [z["general_" + k] for k in ("count", "flipCount", "lostCount", "gainedCount")]
    )
    return np.array(ok), general, damaged


def report():
    p = io.load(policy.DEST, PINS[6151])
    z = io.load(score.DEST, PINS[6153])
    controls_ok, general, broken = (
        np.stack(x) for x in zip(*(controls(i) for i in range(2)), strict=True)
    )
    dist = z["weights"].sum((1, 2)) / 3
    truth = z["weights"][:, 1].sum(1) / z["weights"].sum((1, 2))
    prob = np.concatenate([p["prob"], 1 / (1 + np.exp(-broken[:, None]))], 1)
    first = np.where(prob >= 0.5, truth, 1 - truth)
    buy = np.maximum(prob, 1 - prob) < 0.86
    cost = np.where(buy, 0.14, 1 - first)
    values = np.stack((first, buy, cost), -1)
    bins = p["paths"][N:].sum(1) // 2 + 1
    mass = np.bincount(bins, weights=dist)
    strata = np.stack(
        [
            np.einsum("abnk,n->abk", values[:, :, bins == j], dist[bins == j]) / mass[j]
            for j in range(3)
        ],
        2,
    )
    overall = values.transpose(0, 1, 3, 2) @ dist
    np.testing.assert_allclose(overall[:, :9], z["avg"][..., [0, 2, 4]], atol=1e-12)
    flip = (
        np.stack(
            [(prob[:, 0] >= 0.5) != (prob[:, -1] >= 0.5), buy[:, 0] != buy[:, -1]], 1
        )
        @ dist
    )
    passed = np.concatenate((z["criteria"][:, :4], controls_ok), 1).all(1)
    return {
        "run": 6154,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6149, 6150, 6151, 6153)],
        "arms": (*policy.ARMS, "damaged"),
        "models": policy.MODELS,
        "layout": "Strata negative, mixed, positive by clean path direction. Metrics initial accuracy, inspection rate, cost. Damaged changes first stored report without relabeling. Flip columns first choice and purchase. General rows correct on both, any changed, lost, gained. Columns baseline/off/forced. Pass excludes distinct advantage.",
    }, {
        "controls": controls_ok,
        "general": general,
        "mass": mass,
        "strata": strata,
        "overall": overall,
        "flip": flip,
        "passed": passed,
        "distinct": passed & z["criteria"][:, 4],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
