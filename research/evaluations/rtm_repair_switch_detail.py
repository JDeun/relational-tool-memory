"""R6198. Movement, stable cost, return and uniqueness under frozen gates."""

import numpy as np
import rtm_repair_switch_dense as dense
import rtm_repair_switch_fixed as fixed

online = dense.online
plan = online.plan
io = plan.io
PINS = plan.PINS
DEST = plan.data.file(6198, "switch-detail")
ARMS = (*plan.ARMS, *plan.DENSE, "fixed")
EXTERNAL = (3, 4, 5, 6, 7, 9, 10, 11)
WINDOWS = ((0, 8), (24, 40), (40, 48), (72, 88), (88, 96), (112, 128))


def gates(avg, win):
    # Averages over both initial directions, separately by time regime.
    cost = avg[..., 2]
    mix = cost[..., 0]
    delta = cost[..., -1] - mix
    ret = win[:, 2, ..., 0, 2]
    wide = cost.mean(1)
    best = wide[..., list(EXTERNAL)].min(-1)
    gain = best - wide[..., 0]
    rules = np.stack(
        [
            delta[:, 0] >= -0.015 - 1e-12,
            delta[:, 1] >= 0.03 - 1e-12,
            delta[:, 2] >= 0.03 - 1e-12,
            mix[:, 1] <= 0.135 + 1e-12,
            mix[:, 2] <= 0.135 + 1e-12,
            ret[:, 3] <= 0.13 + 1e-12,
            ret[:, 5] <= 0.13 + 1e-12,
        ],
        -1,
    )
    ok = rules.all(-1)
    return {
        "rules": rules,
        "passed": ok,
        "gain": gain,
        "distinct": ok & (gain >= 0.005 - 1e-12),
        "fixedSavings": delta,
        "threeMeans": wide,
    }


def report():
    runs = ((6195, online), (6196, dense), (6197, fixed))
    results = [io.load(m.DEST, PINS[n]) for n, m in runs]
    y = np.stack(
        [
            np.concatenate([d[pre + "_metrics"] for d in results], -2)
            for pre in plan.COHORTS
        ]
    )
    if y.shape != (2, 6, 128, 2, 2, 13, 4):
        raise ValueError("Mismatched results")
    series = y.reshape(2, 3, 2, 128, 2, 2, 13, 4).mean(2)
    avg = series.mean(2)
    win = np.stack([series[:, :, a:b].mean(2) for a, b in WINDOWS], 2)
    return {
        "run": 6198,
        "registration": plan.REG,
        "sources": [PINS[n] for n, m in runs],
        "arms": ARMS,
        "metrics": online.METRICS,
        "windows": WINDOWS,
        "layout": "Cohort, schedule kind, optional window, seed, model, policy, metric. Gates by cohort, seed, model: stable margin, permanent and returning savings, permanent and returning purchase-all margins, late reversed and recovered costs. Gain uses the strongest single external comparator after averaging all schedules.",
    }, {"avg": avg, "win": win, **gates(avg, win)}


if __name__ == "__main__":
    io.save(DEST, *report())
