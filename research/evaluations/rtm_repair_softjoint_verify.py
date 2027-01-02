"""R7167. Replay score interactions, vote routing, numeric contrasts and hard control."""

import numpy as np
import rtm_repair_softjoint_score as score
from rtm_repair_softjoint_check import reconstruct
from rtm_repair_softjoint_counts import totals

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7167, "verify")


def margins(fixed, raw):
    # Reverse the order of subtraction relative to the matrix product.
    a = raw.astype(float)
    per = a[..., 0, :] - a[..., 1, :]
    values = per[..., 0] - per[..., 1]
    out = np.empty((2, 4, 25, 128))
    out[:, :, 0] = values[:, 5:9]
    out[:, :, 1:13] = fixed["readers"][:4]
    out[:, :, 13] = values[:, 0, None]
    out[:, :, 18] = fixed["signal"][:4]
    for j in range(4):
        out[:, :, 14 + j] = out[:, :, 13] + (4**j) * out[:, :, 12]
        out[:, :, 19 + j] = out[:, :, 13] + (4**j) * out[:, :, 18]
    out[:, :, 23] = values[:, 19:23]
    out[:, :, 24] = values[:, [3, 27, 28, 29]]
    return out


def validate(policy, target, x, index, passed, result, hard):
    if not np.allclose(policy["margins"], x, atol=1e-12, rtol=0):
        raise ValueError("Raw scores changed")
    belief, decision, error = reconstruct(
        target["q"], target["matches"], x, 2 * index[:, 0] + index[:, 1]
    )
    if (
        not np.allclose(belief, policy["belief"], atol=1e-12, rtol=0)
        or (error > 1e-12).any()
    ):
        raise ValueError("Inconsistent posterior decomposition")
    if not np.array_equal(decision, policy["decision"]):
        raise ValueError("Vote mismatch")
    expected = totals(decision, index, passed)
    if result.keys() != expected.keys() or not all(
        np.allclose(result[k], a, atol=1e-12, rtol=0) for k, a in expected.items()
    ):
        raise ValueError("Policy score changed")
    if not np.allclose(hard, expected["mean"][..., 0, :], atol=1e-12, rtol=0):
        raise ValueError("Hard correction differs from R7163")
    changes = np.count_nonzero(
        decision[..., 2, :, :] != decision[..., 1, :, :], axis=(1, 2, 3, 4, 6)
    )
    return {
        "identityError": error,
        "changed": changes,
        "both": expected["both"],
        "passed": passed,
    }


def report():
    src = p.p.panel.src
    index = io.load(src.DEST, PINS[7153])["index"]
    raw = np.stack(
        [
            io.load(src.file(7154 + j, name), PINS[7154 + j])["logits"]
            for j, name in enumerate(src.MODELS)
        ]
    )
    fixed = io.load(p.p.panel.DEST, PINS[7156])
    passed = io.load(src.file(7158, "verify"), PINS[7158])["passed"]
    target = io.load(p.p.DEST, PINS[7162])
    hard = io.load(p.p.file(7163, "score"), PINS[7163])["mean"][..., 3, :]
    policy = io.load(p.DEST, PINS[7165])
    result = io.load(score.DEST, PINS[7166])
    check = validate(policy, target, margins(fixed, raw), index, passed, result, hard)
    return {
        "run": 7167,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (7153, 7154, 7155, 7156, 7158, 7162, 7163, 7165, 7166)
        ],
        "layout": "Maximum interaction identity error and raw joint vs product decision changes by model and reader. Changes count counterfactual cells, not independent observations.",
    }, check


if __name__ == "__main__":
    io.save(DEST, *report())
