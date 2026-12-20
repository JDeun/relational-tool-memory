"""R6206. Distinguish fine state storage from a change in internal write strength."""

import numpy as np
import rtm_repair_scale_reference as reference

active = reference.active
policy = active.policy
plan = active.plan
io = plan.io
PINS = plan.PINS
DEST = plan.base.data.file(6206, "scale-detail")
ARMS = (*policy.ARMS, "coarse", "fixed")


def windows(first, last):
    return [(first, first + 8), (last - 16, last), (last, last + 8), (112, 128)]


def score(avg, win):
    # Schedule pair, cohort, environment, seed, backbone, arm, metric.
    cost = avg[..., 2]
    primary = cost[..., 0]
    fixed = cost[..., -1] - primary
    coarse = cost[..., 8] - primary
    linear = cost[..., 1] - primary
    ret = win[:, :, 2, ..., 0, 2]
    mean = cost.mean(2)
    gap = mean[..., 3:8].min(-1) - mean[..., 0]
    checks = np.stack(
        [
            fixed[:, :, 0] >= -0.015 - 1e-12,
            fixed[:, :, 1] >= 0.03 - 1e-12,
            fixed[:, :, 2] >= 0.03 - 1e-12,
            primary[:, :, 1] <= 0.135 + 1e-12,
            primary[:, :, 2] <= 0.135 + 1e-12,
            ret[:, :, 1] <= 0.13 + 1e-12,
            ret[:, :, 3] <= 0.13 + 1e-12,
            coarse[:, :, 2] >= 0.005 - 1e-12,
        ],
        axis=-1,
    )
    ok = checks.all(-1)
    return {
        "fixed": fixed,
        "coarse": coarse,
        "linear": linear,
        "gain": gap,
        "rules": checks,
        "passed": ok,
        "distinct": ok & (gap >= 0.005 - 1e-12),
    }


def report():
    p = io.load(active.DEST, PINS[6204])
    r = io.load(reference.DEST, PINS[6205])
    y = np.stack(
        [
            np.concatenate([p[pre + "_metrics"], r[pre + "_metrics"]], -2)
            for pre in plan.COHORTS
        ]
    )
    if y.shape != (2, 18, 128, 2, 2, 10, 4):
        raise ValueError("Unexpected schedules or metrics")
    series = y.reshape(2, 3, 3, 2, 128, 2, 2, 10, 4).mean(3).swapaxes(0, 1)
    avg = series.mean(3)
    win = np.stack(
        [
            np.stack(
                [block[:, :, start:end].mean(2) for start, end in windows(*pair)],
                axis=2,
            )
            for block, pair in zip(series, plan.TIMES, strict=True)
        ]
    )
    return {
        "run": 6206,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6204, 6205)],
        "arms": ARMS,
        "metrics": active.online.METRICS,
        "windows": [windows(*pair) for pair in plan.TIMES],
        "layout": "Previous, early and late schedules, cohort, environment, optional window, seed, backbone, arm, metric. The last two schedules are primary. Rules: stable loss, switch/return savings, switch/return ceilings, late reversal/return ceilings, improvement over coarse on return. Positive savings favor damped.",
    }, {"avg": avg, "win": win, **score(avg, win)}


if __name__ == "__main__":
    io.save(DEST, *report())
