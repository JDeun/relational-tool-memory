"""R6161. Reweight the same blind decisions under a hidden rise in report errors."""

import numpy as np
import rtm_repair_balance_actions as actions
import rtm_repair_balance_check as audit
import rtm_repair_bridge_score as base

policy = actions.policy
data = actions.data
N = data.N
PINS = data.PINS
io = data.io
DEST = data.file(6161, "balance-score")
PERCENT = (5, 12)


def slice_rows(a, j):
    return {k: v[j] for k, v in a.items()}


def report():
    a, p, b = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6156, data), (6159, policy), (6160, actions))
    ]
    rows = []
    weights = []
    floors = []
    errors = []
    for q in PERCENT:
        both = []
        checks = []
        w = []
        for j in range(2):
            x = policy.cohort(a, j)
            pred = slice_rows(p, j)
            metrics, mass, _ = base.evaluate(x, pred, slice_rows(b, j), q / 100)
            both.append(metrics)
            w.append(mass)
            checks.append(
                audit.check(
                    base.history(x),
                    x["raw"][N:],
                    x["pair"][N:] - 3,
                    pred["prob"],
                    pred["buy"],
                    metrics,
                    q,
                )
            )
        np.testing.assert_array_equal(w[0], w[1])
        rows.append(np.stack(both))
        weights.append(w[0])
        floors.append(float(audit.optimum(q)["cost"]))
        errors.append(checks)
    per = np.stack(rows)
    avg = per.mean(axis=-2)
    if avg.shape != (2, 2, 2, 9, 5):
        raise ValueError("Unexpected arm or metric axis")
    return {
        "run": 6161,
        "sources": [PINS[n] for n in (6156, 6159, 6160)],
        "registration": data.REG,
        "rates": PERCENT,
        "variants": policy.VARIANTS,
        "arms": policy.ARMS,
        "metrics": base.METRICS,
        "layout": "Noise, training, backbone, arm, pair, metric. Avg removes pair. Each noise distribution integrates over the same decisions. Error shows independent latent audit discrepancy.",
    }, {
        "per": per,
        "avg": avg,
        "weights": np.stack(weights),
        "floor": np.array(floors),
        "error": np.array(errors),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
