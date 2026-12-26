"""R6175. Compute expected repair quality from the exact hidden-variable distribution."""

import numpy as np
import rtm_repair_triplet_actions as actions
import rtm_repair_triplet_oracle as oracle

policy = actions.policy
io = actions.io
data = actions.data
PINS = actions.PINS
DEST = data.file(6175, "triplet-score")
METRICS = ("first", "brier", "buy", "error", "cost")


def canonical(a, pre):
    def get(k):
        return a[pre + "_" + k]

    sign = get("report") * np.where(get("receipt") == "", 1, -1)
    return np.take_along_axis(sign, get("order").argsort(1), 1)


def weights(a, pre, paths):
    hist = canonical(a, pre)
    law = oracle.distribution(paths)
    raw = a[pre + "_raw"]
    pair = a[pre + "_pair"] - 3
    for k in range(3):
        for direction in (-1, 1):
            rows = hist[(pair == k) & (raw == direction)]
            if len(rows) != len(law) or set(map(tuple, rows)) != law.keys():
                raise ValueError("Incomplete population")
    mass, correct = np.array([law[tuple(h)] for h in hist], float).T
    prob = np.where(raw > 0, correct, 1 - correct)
    return (
        mass[:, None, None]
        / 2
        * np.stack([1 - prob, prob], 1)[:, :, None]
        * np.array([0.9, 0.1])
    )


def evaluate(a, p, b, pre, paths):
    w = weights(a, pre, paths)
    pair = a[pre + "_pair"] - 3
    err = (~b[pre + "_success"]).astype(float)
    buy = p[pre + "_buy"][..., None, None]
    loss = (p[pre + "_prob"][..., None, None] - np.arange(2)[:, None]) ** 2
    values = np.stack(
        np.broadcast_arrays(b[pre + "_initial"], loss, buy, err, err + 0.04 * buy), -1
    )
    by = np.stack(
        [
            np.einsum("smanijk,nij->smak", values[:, :, :, pair == j], w[pair == j])
            for j in range(3)
        ],
        3,
    )
    return by, w


def report():
    a, p, b = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6170, data), (6173, policy), (6174, actions))
    ]
    out = {}
    by = []
    for paths, pre in enumerate(policy.COHORTS, 2):
        metrics, w = evaluate(a, p, b, pre, paths)
        out[pre + "_weight"] = w
        by.append(metrics)
    per = np.stack(by)
    avg = per.mean(-2)
    floor = np.array([float(oracle.optimum(j)["cost"]) for j in (2, 3)])
    if (
        avg.shape != (2, 2, 2, 9, 5)
        or (per[..., -1] < floor[:, None, None, None, None] - 1e-12).any()
    ):
        raise ValueError("Invalid population scores")
    return {
        "run": 6175,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6170, 6173, 6174)],
        "arms": policy.ARMS,
        "metrics": METRICS,
        "layout": "Path count, seed, backbone, arm, operation pair, metric. Avg removes operation axis only.",
    }, {**out, "per": per, "avg": avg, "floor": floor}


if __name__ == "__main__":
    io.save(DEST, *report())
