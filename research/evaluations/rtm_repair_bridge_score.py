"""R6153. Score interventions by exact population mass and audit via latent enumeration."""

import numpy as np
import rtm_repair_bridge_actions as actions
import rtm_repair_bridge_check as audit
import rtm_repair_bridge_oracle as oracle

policy = actions.policy
data = actions.data
io = actions.io
PINS = actions.PINS
N = data.N
DEST = data.file(6153, "bridge-score")
METRICS = ("first", "brier", "buy", "error", "cost")


def distribution(a, p, q=0.05):
    # Each triple of observed signs has four equiprobable realizations per parity.
    # Given the hidden query orientation, paths use independent interior endpoints.
    path = p["paths"][N:]
    rate = (1 + (1 - 2 * q) ** 3) / 2
    pos = np.where(path == 1, rate, 1 - rate).prod(1)
    neg = np.where(path == -1, rate, 1 - rate).prod(1)
    mass = (pos + neg) / 64
    trust = ((1 - q) * pos + q * neg) / (pos + neg)
    first = np.where(a["raw"][N:] == 1, trust, 1 - trust)
    w = (
        mass[:, None, None]
        * np.stack([1 - first, first], 1)[:, :, None]
        * np.array([0.9, 0.1])
    )
    return w, trust


def history(a):
    sign = a["report"][N:] * np.where(a["receipt"][N:] == "", 1, -1)
    return np.take_along_axis(sign, a["order"][N:].argsort(1), axis=1)


def evaluate(a, p, b, q):
    pair = a["pair"][N:] - 3
    w, trust = distribution(a, p, q)
    np.testing.assert_allclose([w[pair == i].sum() for i in range(3)], 1)
    fail = (~b["success"]).astype(float)
    loss = (p["prob"][..., None, None] - np.arange(2)[:, None]) ** 2
    buy = p["buy"][..., None, None]
    rows = np.stack(
        np.broadcast_arrays(b["initial"], loss, buy, fail, fail + 0.04 * buy), -1
    )
    metrics = np.stack(
        [
            np.einsum("abnijk,nij->abk", rows[:, :, pair == i], w[pair == i])
            for i in range(3)
        ],
        2,
    )
    return metrics, w, trust


def report():
    a, p, b = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6148, data), (6151, policy), (6152, actions))
    ]
    pair = a["pair"][N:] - 3
    metrics, w, trust = evaluate(a, p, b, 0.05)
    err = audit.check(history(a), a["raw"][N:], pair, p["prob"], p["buy"], metrics)
    opt = oracle.optimum()
    ref = float(opt["cost"])
    avg = metrics.mean(2)
    first = avg[:, :, 0]
    cost = avg[:, :, -1]
    rules = np.stack(
        [
            first[:, 0] - first[:, [1, 3]].max(-1) >= 0.1 - 1e-12,
            cost[:, 0] <= 0.13 + 1e-12,
            cost[:, 0] - ref <= 0.01 + 1e-12,
            metrics[:, 0, :, -1].max(1) <= 0.14 + 1e-12,
            cost[:, 4:7].min(-1) - cost[:, 0] >= 0.005 - 1e-12,
        ],
        1,
    )
    return {
        "run": 6153,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6148, 6151, 6152)],
        "arms": policy.ARMS,
        "models": policy.MODELS,
        "metrics": METRICS,
        "auditGap": err,
        "optimal": {k: float(x) for k, x in opt.items()},
        "layout": "Per-pair metrics, then average over three operations. Criteria in order first gain, always-inspect gain, distance to optimum, worst operation, advantage over counts and both external learners. Separate controls in R6154.",
    }, {
        "metrics": metrics,
        "avg": avg,
        "weights": w,
        "trust": trust,
        "criteria": rules,
        "gap": cost - ref,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
