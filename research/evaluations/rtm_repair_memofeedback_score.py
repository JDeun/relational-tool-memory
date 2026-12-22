"""R7540. Fourteen planned contrasts for feedback versus alternative readouts."""

import numpy as np
import rtm_repair_memofeedback_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7540, "score")
LOCK = "a2aebb94da2fd15e5c031cb1eba8b9d9a6d738c249ffe25d307b9b6d93b550a5"
COMMIT = "4c6b48b19e1f93ab4900a145b191b95f6104d377"


def evaluate(z):
    x, v = z["paths"], z["votes"]
    if (
        any(
            a.shape != (2, 32, 2, 2, 2, 2, 2, 7, 9)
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
    fn = x.reshape(2, 32, 2, 4, 2, 2, 7, 9)[:, :, :, [0, 3]]
    points = 1 + fn * np.array([1, -1])[:, None, None]
    lang = points.mean((1, 3, 4, 5)) / 2
    acc = lang.mean(1)
    paired = points[..., 0, :].sum((2, 3, 4, 5)).reshape(2, 2, 16, 9).sum(1)
    delta = paired[..., :1] - paired[..., 1:8]
    pv = np.apply_along_axis(exact, 1, delta) / 65536.0
    adj = holm(pv)
    passed = (
        (adj <= 0.05)
        & (delta.sum(1) / 1024 >= 0.02)
        & (lang[:, :, 0, :1] > lang[:, :, 0, 1:8]).all(1)
    )
    main = fn[..., 0, 0]
    disabled = fn[..., 0, 4]
    different = (main != disabled).sum((1, 2, 3, 4, 5))
    changed = (fn[..., 0, :1] != fn[..., 0, :]).sum((1, 2, 3, 4, 5))
    gain = points[..., 0, 0] - points[..., 0, 4]
    helped = np.maximum(gain, 0).sum((1, 2, 3, 4, 5)) / 2
    harmed = -np.minimum(gain, 0).sum((1, 2, 3, 4, 5)) / 2
    if not np.array_equal(held := helped - harmed, delta[:, :, 3].sum(1) / 2):
        raise ValueError(f"Disagreement {held}")
    return {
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
    if LOCK != PINS[7539]:
        raise ValueError("Changed choices")
    return {
        "run": 7540,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "512 true function cases for main test and 1024 conditions including source selection for secondary. Rates by state and method in R7539 order. Gains and harms versus disabled scales.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
