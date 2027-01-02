"""R6525. Action scores after single-source corruption and optional recovery."""

import numpy as np
import rtm_repair_equivariant_check as check
import rtm_repair_equivariant_score as score
import rtm_repair_recheck_score as damage

PINS = check.PINS
io = score.io
DEST = score.data.file(6525, "damage")
COMPS = ((0, 1), (2, 0), (2, 3))
ARMS = (0, 2)
# Use the action column of R6505. This experiment contains no report requests.
ACTIVE = np.array([[True] * 48, [False] * 48])
UNUSED = np.zeros((2, 48), int)


def compare(rate):
    internal = np.take(rate, ARMS, axis=4)
    gains = np.stack([internal[:, 2, a] - internal[:, 2, b] for a, b in COMPS], 1)
    best = np.stack(
        [
            rate[:, :, :, :, 1],
            rate[:, :, :, :, score.policy.EXT].max(4),
            rate[:, :, :, :, score.policy.MATCH].max(4),
        ],
        -1,
    )
    margins = internal[..., None] - best[:, :, :, :, None]
    unique = (margins >= np.array([0.03, 0.01, 0.01]) - 1e-12).all(-1)
    return {
        "diff": gains,
        "tests": gains >= 0.001 - 1e-12,
        "margins": margins,
        "unique": unique,
    }


def report():
    _, _, sign, c = score.inputs()
    x = io.load(check.DEST, PINS[6524])
    y = io.load(score.DEST, PINS[6520])
    z = np.stack(
        [
            damage.sweep(sign[m], ACTIVE, UNUSED, y["topic"], c, x["inspect"][m])[
                ..., [0, 2]
            ]
            for m in range(2)
        ]
    )
    rate = z[..., 0]
    np.testing.assert_allclose(
        rate[:, 0],
        np.broadcast_to(y["rate"][:, None], rate[:, 0].shape),
        atol=1e-12,
        rtol=0,
    )
    error = abs(z[..., 1] - x["cost"].mean(2)[:, None, :, None, None, :])
    np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
    return {
        "run": 6525,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6441, 6513, 6516, 6519, 6520, 6524)],
        "rules": check.RULES,
        "errors": damage.ERROR.tolist(),
        "pairs": COMPS,
        "arms": ARMS,
        "layout": "Action and inspection rates by model, damage, rule, seed, head and group. Diffs at 40% by contrast, seed, arm (joint, base), group. Margins for each arm against inactive, strongest direct, strongest fixed within the same condition. No report requests.",
    }, {"values": z, "maxCostError": np.array(error.max()), **compare(rate)}


if __name__ == "__main__":
    io.save(DEST, *report())
