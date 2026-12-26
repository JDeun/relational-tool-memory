"""R6168. Fixed thresholds, separated transition and steady-state performance."""

import numpy as np
import rtm_repair_window_score as score

policy = score.policy
PINS = score.PINS
io = score.io
DEST = policy.data.file(6168, "window-detail")


def summarize(values):
    blocks = values.reshape(6, 2, 3, 128, 3, 3)
    avg = blocks.mean((1, 2, 3))
    early = blocks[:, :, 1:, :16].mean(3)
    late = blocks[:, :, :, -64:].mean(3)
    cost = avg[..., 2]
    lateRegret = late[..., 2] - late[-1, ..., 2]
    earlyRegret = early[..., 2] - early[-1, ..., 2]
    rules = np.stack(
        [
            cost[3] - cost[:3] >= 0.01 - 1e-12,
            cost[4] - cost[:3] >= 0.01 - 1e-12,
            cost[:3] - cost[5] <= 0.015 + 1e-12,
            lateRegret[:3].max((1, 2)) <= 0.01 + 1e-12,
        ],
        -1,
    )
    return {
        "avg": avg,
        "early": early,
        "late": late,
        "earlyRegret": earlyRegret,
        "lateRegret": lateRegret,
        "rules": rules,
        "passed": rules[0].all(-1),
    }


def report():
    s = io.load(score.DEST, PINS[6167])
    out = summarize(s["value"])
    np.testing.assert_allclose(out["avg"], s["avg"], atol=1e-12)
    return {
        "run": 6168,
        "registration": policy.REG,
        "source": PINS[6167],
        "methods": score.METHODS,
        "metrics": score.METRICS,
        "arms": policy.ARMS,
        "layout": "Early first 16 after each transition, late last 64 of every block. Rule axes window, reader, gate. Gates fixed gain, always gain, oracle gap, maximum late gap. Only 32 determines pass.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
