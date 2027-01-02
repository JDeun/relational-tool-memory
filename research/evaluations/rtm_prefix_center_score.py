"""R5886. Reused examples diagnose retrieval and verification separately."""

import numpy as np
import rtm_prefix_center as frozen
import rtm_prefix_score as score
import rtm_prefix_signal as path

LOCK = frozen.locks.PINS.get(5885)
io = frozen.io
DEST = frozen.plan.data.file(5886, "center-score")


def compare(x, y):
    sign = 2 * y.astype(float) - 1
    if (
        x.shape != (2, 6, 112)
        or not np.isfinite(x).all()
        or y.shape != (48,)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid signal or target")
    hits = path.align(x[:, :, 64:], sign)
    correct = hits.sum(-1)
    paired = (hits[:, 1] - hits[:, 0]).reshape(2, 12, 4).mean(-1)
    se = paired.std(axis=-1, ddof=1) / np.sqrt(12)
    passed = (correct[:, 1] - correct[:, 0] >= 4) & (paired.mean(-1) - 2 * se > 0)
    return {
        "hits": hits,
        "correct": correct,
        "retrievalDiff": paired,
        "retrievalSE": se,
        "retrievalPass": passed,
    }


def report():
    v = io.load(frozen.DEST, LOCK)
    for i in range(2):
        np.testing.assert_array_equal(
            v["mask"][i, 0], frozen.plan.inspect.plan(v["prob"][i])["mask"]
        )
    events = score.trial.execute(
        v["mask"].reshape(-1, 2, 48), source=frozen.plan.data, digest=score.OBS
    )
    raw = score.aggregate(v, events, single_draws=False)
    old = io.load(score.DEST, path.LOCK)
    for k in ("truth", "targets"):
        np.testing.assert_array_equal(old[k], events[k])
    np.testing.assert_array_equal(raw["tool"][:, :, 1], old["tool"][:, :, 1])
    raw.update(compare(v["signals"], events["truth"][0, 0]))
    prev = io.load(path.DEST, frozen.locks.PINS[5875])
    np.testing.assert_array_equal(raw["hits"][:, 0], prev["items"][:, 0])
    # These two separate preregistered tests replace the all-comparator screen.
    del raw["adopt"]
    raw["decisions"] = np.array(
        [raw["retrievalPass"].all(), raw["pass"][:, 0, 1].all()]
    )
    return {
        "run": 5886,
        "registration": frozen.REG,
        "source": LOCK,
        "models": frozen.plan.MODELS,
        "arms": frozen.ARMS,
        "signals": frozen.SIGNALS,
        "rules": frozen.plan.RULES,
        "decisions": raw["decisions"].tolist(),
        "axes": "correct: model,signal. decisions: retrieval improvement then centered mixture over direct. Scores use R5873 axes on the same tools.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
