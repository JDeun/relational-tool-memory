"""R6268. Separate useful switching and unique internal gains."""

import numpy as np
import rtm_repair_credit_score as score

policy = score.probe.policy
data = score.data
io = data.io
PINS = data.PINS
DEST = data.file(6268, "detail")


def metrics(family, choices, y):
    held = family >= 3
    test = y[:, :, :, held]
    pooled = test.mean((-3, -2, -1))
    by_tool = np.stack(
        [y[:, :, :, family == j].mean((-3, -2, -1)) for j in range(3, 6)], -1
    )
    levels = test.mean((-3, -2))
    agree = test[..., [0, 3], :].mean((-3, -2, -1))
    conflict = test[..., [1, 2], :].mean((-3, -2, -1))
    x = choices[:, :, :, held]
    flip = x != x[..., ::-1]
    switch = flip[..., [1, 2], :].mean((-3, -2, -1))
    stable = flip[..., [0, 3], :].mean((-3, -2, -1))
    by_source = np.stack(
        [
            (levels[:, :, 0, :2] - levels[:, :, 7, :2]).mean(-1),
            (levels[:, :, 0, 2:] - levels[:, :, 8, 2:]).mean(-1),
        ],
        -1,
    )
    primary = pooled[:, :, 0]
    gains = primary[..., None] - pooled[:, :, [5, 4, 6]]
    checks = np.concatenate(
        [
            gains[..., :2] >= 0.03 - 1e-12,
            gains[..., 2:] >= -0.005 - 1e-12,
            switch[:, :, 0, None] >= 0.9,
            by_source >= 0.03 - 1e-12,
        ],
        -1,
    )
    lead = primary - pooled[:, :, 6:].max(-1)
    loss = by_tool[:, :, 6:].max(2) - by_tool[:, :, 0]
    passed = checks.all(-1)
    distinct = passed & (lead >= 0.01 - 1e-12) & (loss.max(-1) <= 0.02 + 1e-12)
    return {
        "pooled": pooled,
        "byTool": by_tool,
        "levels": levels,
        "agree": agree,
        "conflict": conflict,
        "switch": switch,
        "stable": stable,
        "sourceGains": by_source,
        "gains": gains,
        "checks": checks,
        "lead": lead,
        "loss": loss,
        "passed": passed,
        "distinct": distinct,
    }


def report():
    a = io.load(data.DEST, PINS[6262])
    x = io.load(policy.DEST, PINS[6265])
    y = io.load(score.DEST, PINS[6267])
    return {
        "run": 6268,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6262, 6265, 6267)],
        "models": policy.old.NAMES,
        "arms": policy.ARMS,
        "layout": "Model, seed, arm and optional tool or c level. Gains compare no write, previous write, direct. Source gains compare fixed recent when aggregate is better, then fixed aggregate when recent is better. Switch and stable count changes under credit reversal, conditional on disagreeing or agreeing sources.",
    }, metrics(a["family"], x["choice"], y["success"])


if __name__ == "__main__":
    io.save(DEST, *report())
