"""R6609. Recover the intended action from criterion order and ordinal cue."""

import numpy as np
import rtm_repair_ordinal_policy as policy

data = policy.data
io = data.io
PINS = data.PINS
FREEZE = "fd9bc75111e4c7be61937cf03acf2a4b9268daad"
DEST = data.file(6609, "score")


def grade(score, language):
    active = score >= 0
    target = np.eye(2, dtype=bool)
    correct = active == target
    joint = correct.all((-1, -2))
    pos = active[..., target].mean(-1)
    false = active[..., ~target].mean(-1)
    dif = score[..., target].mean(-1) - score[..., ~target].mean(-1)
    stats = np.stack([pos, false, joint, correct.mean((-1, -2)), dif], -1)
    rates = np.stack([stats[..., language == j, :].mean(-2) for j in (0, 1)], -2)
    checks = np.stack(
        [rates[..., 0] >= 0.9, rates[..., 1] <= 0.05, rates[..., 2] >= 0.8], -1
    )
    return {
        "correct": correct,
        "joint": joint,
        "contrast": dif,
        "rates": rates,
        "checks": checks,
    }


def report():
    z = io.load(data.DEST, PINS[6605])
    pred = io.load(policy.DEST, PINS[6608])
    score = pred["score"][:, :, z["restore"]]
    np.testing.assert_array_equal(score >= 0, pred["active"][:, :, z["restore"]])
    np.testing.assert_array_equal(
        score[:, 2:4, :, :, 0][:, :, :, 0], score[:, 2:4, :, :, 0][:, :, :, 1]
    )
    np.testing.assert_array_equal(
        score[:, 2:4, :, :, 1][:, :, :, 0], score[:, 2:4, :, :, 1][:, :, :, 1]
    )
    return {
        "run": 6609,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[6605], PINS[6608]],
        "gates": policy.gate.NAMES,
        "language": ["en", "ko"],
        "metrics": [
            "priorityOn",
            "literalOn",
            "allFour",
            "accuracy",
            "meanScoreContrast",
        ],
        "layout": "Rates by model, gate, language and metric. Each issue contributes two priority and two literal renderings. Joint requires all four right. Contrasts are within-issue means for positive minus negative instructions.",
    }, grade(score, z["language"])


if __name__ == "__main__":
    io.save(DEST, *report())
