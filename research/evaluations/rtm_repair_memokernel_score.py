"""R7714. Check out-of-panel agreement and family differences against both readouts."""

import numpy as np
import rtm_repair_memokernel_policy as p
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "a8e7831e8ecd3ffdc47a34fe2f137813cd5266d3558d4c5b5aa288d424c769e9"
COMMIT = "ca6e5c3bb57f62666f759331107d57523feb7913"
DEST = p.file(7714, "score")


def confidence(diff):
    avg = diff.mean(1)
    half = 2.131449545559323 * diff.std(1, ddof=1) / 4
    return np.stack((avg - half, avg, avg + half), -1)


def evaluate(z, x):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 4) or x["vote"].shape != (2, 4, 1024, 20):
        raise ValueError("Unexpected panel size")
    for votes, margin in ((v, z["margin"]), (x["vote"], x["margins"])):
        if not np.isfinite(margin).all():
            raise ValueError("Nonfinite output")
        np.testing.assert_array_equal(
            votes, np.where(abs(margin) <= 1.0e-12, 0, np.sign(margin))
        )
    combined = np.concatenate((v, x["vote"]), axis=-1)
    points = (1 + combined * target()[None, :, :, None]) / 2
    by = points.reshape(2, 4, 16, 4, 2, 8, -1)
    fam = by.mean((1, 3, 4, 5))
    all_scores = fam.mean(1)
    both = by.mean((1, 2, 3, 5))
    ci = confidence(fam[..., :1] - fam[..., 4:6])
    old = x["margins"][..., :2]
    se = np.sum((z["margin"][..., :1] - old) ** 2, axis=(1, 2))
    total = np.sum((old - old.mean((1, 2), keepdims=True)) ** 2, axis=(1, 2))
    if (total == 0).any():
        raise ValueError("Constant reference")
    r2 = 1 - se / total
    agree = (v[..., :1] == x["vote"][..., :2]).mean((1, 2))
    delta = points[..., :1] - points[..., 4:6]
    repair = np.maximum(delta, 0).mean((1, 2))
    damage = np.maximum(-delta, 0).mean((1, 2))
    np.testing.assert_allclose(repair - damage, ci[..., 1], atol=1e-14)
    direct = all_scores[:, 12:18].max(-1)
    passed = (
        (agree[:, 1] >= 0.90)
        & (all_scores[:, 0] >= all_scores[:, 4:6].max(1) - 0.01)
        & (both[..., 0] >= both[..., 5] - 0.02).all(1)
    )
    return {
        "overall": all_scores[:, :4],
        "groups": fam[..., :4],
        "language": both[..., :4],
        "ci": ci,
        "reference": all_scores[:, 4:6],
        "referenceLanguage": both[..., 4:6],
        "r2": r2,
        "agreement": agree,
        "repair": repair,
        "damage": damage,
        "direct": direct,
        "gap": all_scores[:, 0] - direct,
        "passed": passed,
        "lowerOK": (ci[..., 0] >= -0.01).all(1),
    }


def report():
    if LOCK != PINS[7713]:
        raise ValueError("Changed policy")
    return {
        "run": 7714,
        "registration": p.REG,
        "sources": [LOCK, PINS[7707]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Reference order symmetric, previous. CI gives lower, mean and upper by paired family across 16 groups. Repair and damage are positive and negative score movements per display with half credit at ties. Direct is the maximum of six alternatives in R7707.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(p.src.file(7707, "policy"), PINS[7707]))


if __name__ == "__main__":
    io.save(DEST, *report())
