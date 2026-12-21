"""R6598. Counterfactual answer changes on matched controls and new ordinary questions."""

import numpy as np
import rtm_repair_replica_activation as activation

score = activation.score
policy = score.policy
PINS = score.PINS
io = score.io
DEST = score.data.file(6598, "harm")


def assess(logits, target, active):
    # Seed, base/off/forced, question, order, token.
    margins = logits[..., 0] - logits[..., 1]
    choice = np.where(margins == 0, -1, (margins < 0).astype(np.int8))
    np.testing.assert_array_equal(choice[:, 0], choice[:, 1])
    if (
        not np.isfinite(logits).all()
        or np.max(abs(logits[:, 0] - logits[:, 1])) > 0.001
    ):
        raise ValueError("Off-path logit drift")
    predicted = np.where(
        active[None, :, :, None], choice[:, None, 2], choice[:, None, 1]
    )
    np.testing.assert_array_equal(predicted[:, 4], choice[:, 2])
    np.testing.assert_array_equal(predicted[:, 5], choice[:, 0])
    good = (choice[:, 0] == target).all(-1)
    correct = (predicted == target).all(-1)
    return np.stack(
        [
            np.broadcast_to(good[:, None], correct.shape),
            correct,
            (predicted != choice[:, None, 0]).any(-1),
            good[:, None] & ~correct,
            ~good[:, None] & correct,
        ],
        -1,
    )


def report():
    u = io.load(policy.gate.DEST, PINS[6594])
    y = io.load(score.DEST, PINS[6596])
    z = io.load(activation.DEST, PINS[6597])
    order = np.empty(48, int)
    order[y["pairs"]] = (np.arange(24) // 2 % 2)[:, None]
    gold = order[:, None] ^ np.arange(2)
    results = []
    for j, name in enumerate(policy.MODELS):
        v = io.load(score.data.file(6592 + j, "apply-" + name), PINS[6592 + j])
        cap = io.load(score.data.file(6588 + j, name), PINS[6588 + j])
        display = v["display"]
        np.testing.assert_array_equal(display[:, 0] + display[:, 1], 1)
        ordinary = cap["logits"][-48:].reshape(24, 2, 2)[
            np.arange(24)[:, None], display
        ]
        arms = []
        for label in policy.ARMS:
            arm = policy.arm(v, label)
            for s in range(2):
                np.testing.assert_array_equal(arm["ordinary_logits"][s, 0], ordinary)
                np.testing.assert_array_equal(
                    arm["literal"][s, 0], cap["literal_logits"].reshape(48, 2, 2)
                )
            literal = assess(arm["literal"], gold, u["active"][j, :, 96:144])
            general = assess(arm["ordinary_logits"], display, u["active"][j, :, 144:])
            arms.append(np.concatenate([literal, general], 2))
        results.append(np.stack(arms, 1))
    flags = np.stack(results)
    counts = np.stack([a.sum(-2) for a in np.split(flags, [48], axis=-2)], -2)
    no_loss = counts[:, :, policy.MAIN, :, :, 3].sum((1, 3)) == 0
    passed = z["classPass"].all(-1) & z["cost"].all((1, 3, 4)) & no_loss
    return {
        "run": 6598,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6588, 6589, 6592, 6593, 6594, 6596, 6597)],
        "metrics": ["baseCorrect", "correct", "flipped", "lost", "gained"],
        "layout": "Counts by model, seed, write, gate, literal or ordinary, metric. Paired correctness requires both orders, flip means any order. Loss means previously correct and now failed. Gate acceptance requires all class, cost and no-loss checks for productSoft.",
    }, {
        "flags": flags,
        "counts": counts,
        "noLoss": no_loss,
        "pass": passed,
        "literalGold": gold,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
