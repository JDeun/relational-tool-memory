"""R6260. Report predeclared gates and the cost of contradictory memories."""

import numpy as np
import rtm_repair_notice_target as target

policy = target.policy
data = target.data
io = target.io
PINS = target.PINS
DEST = data.file(6260, "detail")


def summarize(family, phrase, success):
    held = family >= 3
    test = success[..., held, :]
    pooled = test.mean((-2, -1))
    by_tool = np.stack(
        [success[..., family == f, :].mean((-2, -1)) for f in range(3, 6)], -1
    )
    agreement = np.stack(
        [test[..., idx].mean((-2, -1)) for idx in ([0, 3], [1, 2])], -1
    )
    style = np.stack(
        [
            success[..., held & mask, :].mean((-2, -1))
            for mask in (phrase < 4, phrase >= 4)
        ],
        -1,
    )
    against_off = pooled[:, :, 0] - pooled[:, :, 3]
    external = pooled[:, :, 4:].max(-1)
    lead = pooled[:, :, 0] - external
    loss = by_tool[:, :, 4:].max(2) - by_tool[:, :, 0]
    checks = np.stack(
        [
            against_off >= 0.03 - 1e-12,
            lead >= 0.01 - 1e-12,
            loss.max(-1) <= 0.02 + 1e-12,
        ],
        -1,
    )
    return {
        "pooled": pooled,
        "byTool": by_tool,
        "agreement": agreement,
        "style": style,
        "gain": against_off,
        "lead": lead,
        "loss": loss,
        "checks": checks,
        "passes": checks.all(-1),
    }


def report():
    a = io.load(data.DEST, PINS[6254])
    y = io.load(policy.DEST, PINS[6257])
    z = io.load(target.DEST, PINS[6259])
    held = a["family"] >= 3
    choice = y["choice"][..., held, :]
    impact = np.stack(
        [(choice != choice[..., np.arange(4) ^ k]).sum((-1, -2)) for k in (2, 1)], -1
    )
    data_summary = summarize(a["family"], z["phrase"], z["success"])
    # Counterfactual corruption uses the original outcome distribution.
    damage = y["choice"][..., np.arange(4) ^ 2]
    corrected = damage[..., np.arange(4) ^ 2]
    np.testing.assert_array_equal(y["choice"], corrected)
    return {
        "run": 6260,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6254, 6257, 6259)],
        "models": policy.NAMES,
        "arms": policy.ARMS,
        "layout": "Model, seed and policy. Last axis is held tool, agreement/conflict, ordinary/contrastive language or episode/relation edits. Impact counts decision changes out of 96. Gates are no-write gain, external lead, worst tool loss.",
    }, {**data_summary, "impact": impact, "corrected": corrected}


if __name__ == "__main__":
    io.save(DEST, *report())
