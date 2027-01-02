"""R7479. Test the bounded write, accounting for shared phrasing across domains."""

import numpy as np
import rtm_repair_memobind_policy as p
from rtm_repair_keycluster_score import holm

io, PINS, src = p.io, p.PINS, p.src
LOCK = "bc905a48e944912fe7323191f8c3a6b673a81933da4c984d07330a233ccad58b"
COMMIT = "82aae348af58fa7df00aee0360282b26deb490c6"
DEST = src.file(7479, "score")


def exact(diff):
    if diff.shape != (16,) or diff.dtype.kind != "i" or (abs(diff) > 128).any():
        raise ValueError("Unexpected paired differences")
    distribution = np.ones(1, dtype=np.int64)
    for shift in abs(diff):
        distribution = np.pad(distribution, (2 * shift, 0)) + np.pad(
            distribution, (0, 2 * shift)
        )
    axis = np.arange(len(distribution)) - abs(diff).sum()
    if distribution.sum() != 2**16:
        raise ValueError("Incomplete sign flips")
    return distribution[abs(axis) >= abs(diff.sum())].sum()


def evaluate(z):
    v, g = z["votes"], z["gates"]
    if (
        v.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or g.shape != (2, 32, 2, 2, 2, 5)
        or g.dtype.kind != "b"
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Invalid locked choices")
    source = np.eye(2, dtype=bool)
    correct = g == source[..., None]
    by_language = correct.mean((1, 4)).swapaxes(1, 2)
    both = correct.all(3).mean((1, 2, 3))
    gates_ok = (both >= 0.60) & (by_language.min((1, 2)) >= 0.70)
    # An equality can be true even if both estimates were reversed.
    requested = (z["requested"] < -p.EPS) == np.arange(2)
    called = (z["function"] < -p.EPS) == np.arange(2)
    joint = requested[:, :, :, None, :] & called[..., None]
    cancel = (~requested[:, :, :, None, :]) & (~called[..., None])
    if not np.array_equal(correct[..., 0], joint | cancel):
        raise ValueError("Gate inputs did not yield those predictions")
    names = np.stack(
        [
            requested.mean((1, 3)),
            called.mean((1, 3)),
            joint.mean((1, 3, 4)),
            cancel.mean((1, 3, 4)),
        ],
        axis=-1,
    )

    expected = np.where(
        source[:, :, None, None], np.array([1, -1]), np.array([1, -1])[:, None]
    )
    points = 1 + v * expected[..., None]
    totals = points.sum((2, 3, 4, 5, 6))
    bylang = points.mean((1, 3, 4, 5, 6)) / 2
    accuracy = totals.sum(1) / 2048
    cases = points.reshape(2, 32, 2, 4, 2, 2, 16)
    source_acc = np.stack(
        [cases[:, :, :, ix].mean((1, 2, 3, 4, 5)) / 2 for ix in ([1, 2], [0, 3])],
        axis=1,
    )
    diff = (totals[..., :1] - totals[..., 1:7]).reshape(2, 2, 16, 6).sum(1)
    adjusted = holm(np.apply_along_axis(exact, 1, diff) / 65536.0)
    larger = (bylang[..., :1] > bylang[..., 1:7]).all(axis=1)
    comparison = larger & (diff.sum(1) / 2048 >= 0.02) & (adjusted <= 0.05)
    paths = z["choices"]
    if paths.shape != (*v.shape[:-1], 10) or not np.array_equal(
        paths[..., 2], paths[..., 9]
    ):
        raise ValueError("Missing restoration")
    oracle = (1 + paths * np.array([1, -1])[:, None]) / 2
    only_f = oracle.reshape(2, 32, 2, 4, 2, 2, 10)[:, :, :, [0, 3]]
    return {
        "accuracy": accuracy,
        "byLanguage": by_language,
        "both": both,
        "gatePass": gates_ok,
        "gateAccuracy": correct.mean((1, 2, 3, 4)),
        "component": names,
        "bySource": source_acc,
        "answerByLanguage": bylang,
        "paired": diff,
        "adjusted": adjusted,
        "comparison": comparison,
        "valid": gates_ok[:, 0] & comparison.all(1),
        "functionOnly": only_f.mean((1, 2, 3, 4, 5)),
        "byDomain": totals.reshape(2, 2, 16, 16).mean(2) / 64,
        "gateByStyle": correct.reshape(2, 2, 16, 2, 2, 2, 5).mean((1, 3, 4, 5)),
    }


def report():
    if PINS[7478] != LOCK:
        raise ValueError("Not the frozen policy")
    return {
        "run": 7479,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "16 paired styles, two-sided inclusive sign tests with twelve Holm comparisons. Components requested name, function name, both correct, both wrong by language. Sources slip then function. Function-only order follows R7476 raw paths.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
