"""R6341. Swap historical audits or first replies while holding requests fixed."""

import numpy as np
import rtm_repair_follow_verify as check

score = check.score
io = check.io
PINS = check.PINS
ex = check.ex
priority = check.priority
DEST = check.data.file(6341, "damage")
MODES = ("original", "otherAudits", "invertedReply", "both", "corrected")
STEPS = ("joint/internal", "joint/subtract-switch", "subtract/subtract-switch")


def report():
    v = io.load(score.DEST, PINS[6339])
    p = io.load(priority.DEST, PINS[6337])
    verified = io.load(check.DEST, PINS[6340])
    if verified["maxError"].max() > 1e-10:
        raise ArithmeticError("Verification failed")
    records = io.load(ex.DEST, PINS[6334])["testAudits"]
    branch = p["learned"][:, :, 0]
    values = np.empty((2, 2, 5, 4, 256))
    mismatch = []
    for i, j, e in np.ndindex(2, 2, 4):
        high, low, joint = v["rates"][e]
        np.testing.assert_array_equal(v["rates"][e ^ 1, :2], [high, low])
        prob = np.where(p["choice"][i, j, 0] == 0, v["risk"], 1 - v["risk"])
        selected = low + (high - low) * prob
        evaluate = check.enumerate_group(selected, high + low - selected, joint)
        original = branch[i, j, e]
        other = branch[i, j, e ^ 1]
        damage = other[..., ::-1]
        # Correcting both branch keys must select the previously saved scores.
        restored = branch[i, j, (e ^ 1) ^ 1][..., ::-1][..., ::-1]
        np.testing.assert_array_equal(restored, original)
        for k, rule in enumerate(
            (original, other, original[..., ::-1], damage, restored)
        ):
            values[i, j, k, e] = evaluate(rule)
        mismatch.append((records[e] != records[e ^ 1]).sum(-1))
    np.testing.assert_allclose(
        values[:, :, 0], v["scores"][:, :, score.PRIMARY], rtol=0, atol=1e-10
    )
    np.testing.assert_array_equal(values[:, :, 0], values[:, :, -1])
    stages = v["scores"][:, :, [score.ARMS.index(k) for k in STEPS]]
    effects = np.diff(stages, axis=2).mean((1, 3))
    lost = (values[:, :, :1] - values[:, :, 1:4]).mean((1, 3))
    return {
        "run": 6341,
        "registration": check.REG,
        "sources": [PINS[k] for k in (6334, 6337, 6339, 6340)],
        "modes": MODES,
        "stages": STEPS,
        "layout": "Only the priority lookup changes. Receipt decoding for the final setting remains intact. Loss is original minus perturbed. Steps are successive changes along the declared path, not an additive causal attribution.",
    }, {
        "scores": values,
        "mismatch": np.stack(mismatch).reshape(2, 2, 4, 256)[0, 0],
        "loss": lost.mean(-1),
        "lossInterval": check.bootstrap(lost),
        "steps": stages.mean((1, 3, 4)),
        "effect": effects.mean(-1),
        "effectInterval": check.bootstrap(effects),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
