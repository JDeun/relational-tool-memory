"""R7570. Evaluate the preregistered symmetric mixture and its clean-data identity."""

import numpy as np
import rtm_repair_memoselect_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS, src = p.io, p.PINS, p.src
DEST = src.file(7570, "score")
LOCK = "07ce7e1ba6518041030b52868e5633228a5ab87e5ea582c55fe90a30a0937026"
COMMIT = "262b1b89e328a942c32ac0f8c680013d363fb28b"


def usage(z):
    w = z["weights"]
    if (
        w.shape != (2, 2, 1024, 3)
        or not np.isfinite(w).all()
        or w.min() < 0
        or abs(w.sum(-1) - 1).max() > 1e-5
    ):
        raise ValueError("Unexpected choices")
    i = src.ROWS[:, 2] == src.ROWS[:, 3]
    active = w[:, :, i, :]
    return {
        "sparse": (active == 0).any(-1).mean((1, 2)),
        "only": (active[..., 1:] == 1).any(-1).mean((1, 2)),
        "average": active.mean((1, 2), dtype=float),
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
    for i, j in ((0, 5), (1, 4)):
        np.testing.assert_array_equal(fn[..., i, :], fn[..., ::-1, j, :])
    # Equal priors on true worlds and identical observations make conflict
    # scores complementary for every style, hence also for all sign flips.
    expected = (
        1290 * acc[:, 0] + 330 * (acc[:, 1] + acc[:, 4]) + 50 * acc[:, 5]
    ) / 2000
    np.testing.assert_allclose(expected, 0.19 + 0.62 * acc[:, 0], atol=1e-12, rtol=0)
    paired = points[..., 0, :].sum((2, 3, 4, 5)).reshape(2, 2, 16, 10).sum(1)
    delta = paired[..., :1] - paired[..., 1:9]
    pv = np.apply_along_axis(exact, 1, delta) / 65536.0
    adj = holm(pv)
    passed = (
        (adj <= 0.05)
        & (62 * delta.sum(1) >= 2 * 1024)
        & (acc[:, 0, :1] >= acc[:, 0, 4:5] - 0.01)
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
        **usage(z),
        "expected": expected,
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
    if LOCK != PINS[7569]:
        raise ValueError("Changed choices")
    return {
        "run": 7570,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "512 true function cases for main test and 1024 conditions including source selection for secondary. Expected rate over five source error pairs, other rates in R7569 order. Gains and harms versus fixed training-mean scales.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
