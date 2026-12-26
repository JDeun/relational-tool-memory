"""R6319. Frozen adoption thresholds and comparisons at the same observation cost."""

import numpy as np
import rtm_repair_fifth_score as score

io = score.io
policy = score.policy
PINS = score.PINS
DEST = policy.file(6319, "detail")


def assess(rates):
    avg = rates.mean(-1)
    same = avg[:, :, 0]
    gap = same[:, :, 4, None] - same
    external = avg[:, :, 5:].reshape(*avg.shape[:2], -1).max(-1)
    direct = np.maximum(external, same[:, :, 5:].max(-1))
    world = rates[:, :, 0, 4] - rates[:, :, 0, 0]
    off = avg[:, :, 4].max(-1)
    tol = 1e-12
    checks = np.stack(
        [
            gap[:, :, 0] >= 0.005 - tol,
            gap[:, :, 1] >= 0.001 - tol,
            gap[:, :, 2] >= 0.001 - tol,
            world.min(-1) >= -0.002 - tol,
            same[:, :, 4] >= direct + 0.01 - tol,
            same[:, :, 4] >= off + 0.03 - tol,
        ],
        -1,
    )
    return {
        "avg": avg,
        "gap": gap,
        "direct": direct,
        "off": off,
        "world": world,
        "checks": checks,
        "passed": checks[:, :, :4].all(-1),
        "distinct": checks.all(-1),
    }


def report():
    r = io.load(score.DEST, PINS[6318])
    metrics = assess(r["rates"])
    return {
        "run": 6319,
        "registration": policy.REG,
        "source": PINS[6318],
        "rules": policy.RULES,
        "layout": "Same first decision gaps vs all priorities. First four checks govern adoption. External benchmark includes all direct or external first decisions across all priorities, plus direct estimators after the candidate first decision.",
    }, metrics


if __name__ == "__main__":
    io.save(DEST, *report())
