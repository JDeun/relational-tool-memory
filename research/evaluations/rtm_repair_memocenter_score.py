"""R7555. Sixteen planned contrasts for feedback versus alternative readouts."""

import numpy as np
import rtm_repair_memocenter_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7555, "score")
LOCK = "d211475e2174f6e02c517698908c3db4edd4f6c7fa04f160cacd64aa93315491"
COMMIT = "eada3ed7fe8f93c0a47e43937c785b89d81de29f"


def saturation(z):
    rel, scale = z["relation"], z["scales"]
    if (
        rel.shape != (2, 2, 1024, 2)
        or scale.shape != rel.shape
        or not np.isfinite(rel + scale).all()
        or np.any((scale < 0) | (scale > 2))
    ):
        raise ValueError("Changed gate measurements")
    mask = (src.ROWS[:, 2] == src.ROWS[:, 3])[None, None, :, None] & (rel != 0)
    active = mask.sum((1, 2))
    extreme = (mask & ((scale <= 0.01) | (scale >= 1.99))).sum((1, 2, 3)) / np.maximum(
        1, active.sum(1)
    )
    spread = np.zeros((2, 2))
    for m, k in np.ndindex(2, 2):
        if active[m, k]:
            spread[m, k] = np.std(scale[m, ..., k][mask[m, ..., k]], dtype=float)
    return {
        "active": active,
        "extreme": extreme,
        "spread": spread,
        "unsaturated": (active > 0).all(1) & (extreme < 0.05) & (spread >= 0.05).all(1),
    }


def evaluate(z):
    x, v = z["paths"], z["votes"]
    if (
        any(
            a.shape != (2, 32, 2, 2, 2, 2, 2, 7, 10)
            or a.dtype.kind != "i"
            or not np.isin(a, (-1, 0, 1)).all()
            for a in (x, v)
        )
        or not np.array_equal(z["methods"], p.METHODS)
        or not np.array_equal(z["states"], p.STATES)
    ):
        raise ValueError("Unexpected grid")
    if not np.array_equal(
        v,
        np.where(
            z["use"][..., None, None, None, None],
            x,
            np.array([1, -1])[:, None, None, None],
        ),
    ):
        raise ValueError("Changed selection")
    key = np.where(
        np.eye(2, dtype=bool)[:, :, None, None], [1, -1], np.array([1, -1])[:, None]
    )
    total = (1 + v * key[..., None, None]).mean((1, 2, 3, 4, 5, 6)) / 2
    fn = x.reshape(2, 32, 2, 4, 2, 2, 7, 10)[:, :, :, [0, 3]]
    points = 1 + fn * np.array([1, -1])[:, None, None]
    lang = points.mean((1, 3, 4, 5)) / 2
    acc = lang.mean(1)
    paired = points[..., 0, :].sum((2, 3, 4, 5)).reshape(2, 2, 16, 10).sum(1)
    delta = paired[..., :1] - paired[..., 1:9]
    pv = np.apply_along_axis(exact, 1, delta) / 65536.0
    adj = holm(pv)
    passed = (
        (adj <= 0.05)
        & (delta.sum(1) / 1024 >= 0.02)
        & (lang[:, :, 0, :1] > lang[:, :, 0, 1:9]).all(1)
    )
    main = fn[..., 0, 0]
    fixed = fn[..., 0, 5]
    different = (main != fixed).sum((1, 2, 3, 4, 5))
    changed = (fn[..., 0, :1] != fn[..., 0, :]).sum((1, 2, 3, 4, 5))
    gain = points[..., 0, 0] - points[..., 0, 5]
    helped = np.maximum(gain, 0).sum((1, 2, 3, 4, 5)) / 2
    harmed = -np.minimum(gain, 0).sum((1, 2, 3, 4, 5)) / 2
    if not np.array_equal(held := helped - harmed, delta[:, :, 4].sum(1) / 2):
        raise ValueError(f"Disagreement {held}")
    return {
        **saturation(z),
        "accuracy": total,
        "function": acc,
        "language": lang,
        "different": different,
        "allDifferent": changed,
        "helped": helped,
        "harmed": harmed,
        "p": pv,
        "adjusted": adj,
        "passed": passed,
        "paired": delta,
        "useCount": z["use"].sum((1, 3, 4)),
    }


def report():
    if LOCK != PINS[7554]:
        raise ValueError("Changed choices")
    return {
        "run": 7555,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "512 true function cases for main test and 1024 conditions including source selection for secondary. Rates by state and method in R7554 order. Gains and harms versus fixed training-mean scales.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
