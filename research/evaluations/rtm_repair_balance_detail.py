"""R6162. Direction imbalance, correction, interference and preregistered gates."""

import numpy as np
import rtm_repair_balance_score as score
import rtm_repair_bridge_detail as base

policy = score.policy
data = score.data
N = data.N
PINS = data.PINS
io = data.io
DEST = data.file(6162, "balance-detail")


def by_arm(per):
    # The first draft averaged arms. Check the pair reduction independently.
    if per.shape != (2, 2, 2, 9, 3, 5):
        raise ValueError("Expected rate, training, model, arm, pair, metric")
    return np.einsum("rtmapk->rtmak", per) / 3


def gates(avg, control, direction, floor):
    first = avg[0, :, :, 0, 0]
    cost = avg[:, :, :, 0, -1]
    gap = np.abs(direction[1, :, 0] - direction[1, :, 2])
    external = avg[:, 1, :, 4:7, -1].min(-1)
    rules = np.stack(
        [
            cost[0, 0] - cost[0, 1] >= 0.005 - 1e-12,
            gap <= 0.10 + 1e-12,
            first[0] - first[1] <= 0.005 + 1e-12,
            cost[0, 1] - floor[0] <= 0.01 + 1e-12,
            cost[1, 1] - cost[1, 0] <= 0.005 + 1e-12,
            control.all((0, 2)),
        ],
        1,
    )
    return rules, external - cost[:, 1] >= 0.005 - 1e-12


def report():
    p = io.load(policy.DEST, PINS[6159])
    s = io.load(score.DEST, PINS[6161])
    mask = p["paths"][0, N:].sum(1)
    w = s["weights"][0].sum((1, 2)) / 3
    direction = np.stack(
        [
            np.average(
                p["buy"][:, :, 0, :][..., mask == j], weights=w[mask == j], axis=-1
            )
            for j in (-2, 0, 2)
        ],
        -1,
    )
    controls = []
    general = []
    damaged = []
    for i in range(2):
        z, m = policy.fitted(i)
        ok = []
        for j, meta in enumerate(m["details"]):
            ok.append(
                [
                    np.array_equal(z["states"][j, 0], z["states"][j, 2]),
                    np.array_equal(z["logits"][j, 0], z["logits"][j, 5]),
                    all(n >= 1 and gap <= 0.001 for n, gap in meta["live"]),
                    z["general_flipCount"][j, 1] == 0
                    and z["general_maxLogit"][j, 1] <= 0.001,
                ]
            )
        controls.append(np.array(ok))
        general.append(
            np.stack(
                [
                    z["general_" + k]
                    for k in ("count", "flipCount", "lostCount", "gainedCount")
                ],
                1,
            )
        )
        damaged.append(base.margin(z["logits"][:, 4]))
    controls = np.stack(controls, 1)
    broken = np.stack(damaged, 1)
    truth = s["weights"][0, :, 1].sum(1) / s["weights"][0].sum((1, 2))
    accuracy = np.where(broken >= 0, truth, 1 - truth) @ w
    avg = by_arm(s["per"])
    np.testing.assert_allclose(avg, s["avg"], atol=1e-12)
    rules, unique = gates(avg, controls, direction, s["floor"])
    return {
        "run": 6162,
        "sources": [PINS[n] for n in (6157, 6158, 6159, 6161)],
        "registration": data.REG,
        "layout": "Pair means independently cross-checked with R6161. Direction rows training, model, then reversed/conflict/trusted. Controls training, model, then restored states, logits, live, off. Gates by model: main gain, directional gap, first loss, floor, shift, controls. Unique by rate and model.",
    }, {
        "avg": avg,
        "direction": direction,
        "controls": controls,
        "general": np.stack(general, 1),
        "damagedAccuracy": accuracy,
        "criteria": rules,
        "passed": rules.all(1),
        "unique": unique,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
