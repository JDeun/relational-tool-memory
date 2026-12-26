"""R5884. Evaluate the placement diagnostic alone. Same modules as R5874."""

import numpy as np
import rtm_prefix_reach_plan as candidate
import rtm_prefix_score as score
import rtm_prefix_signal as signal

io = candidate.io
LOCK = candidate.locks.PINS.get(5884)
DEST = score.plan.data.file(5884, "reach-score")


def report():
    saved = io.load(candidate.DEST, LOCK)
    m = saved["mask"]
    np.testing.assert_array_equal(m[0], score.plan.inspect.plan(saved["prob"])["mask"])
    first = io.load(score.plan.DEST, score.LOCK)
    np.testing.assert_array_equal(m[1], first["mask"][1, 1])
    events = score.trial.execute(
        m.reshape(-1, 2, 48), source=score.plan.data, digest=score.OBS
    )
    raw = score.aggregate({"prob": saved["prob"][None], "mask": m[None]}, events)
    original = io.load(score.DEST, signal.LOCK)
    for key in ("targets", "truth"):
        np.testing.assert_array_equal(events[key], original[key])
    for k in ("tool", "before", "count", "mean"):
        for arm in (1, 3, 4, 5):
            np.testing.assert_array_equal(raw[k][0, :, arm], original[k][1, :, arm])
    delta = raw["delta"][0, :, 1:3]
    assert (delta >= saved["lower"] - 1e-12).all() and (
        delta <= saved["upper"] + 1e-12
    ).all()
    signal_path = signal.measure(
        saved["score"][:3, 64:], saved["margin"][64:], events["truth"][0, 0]
    )
    return {
        "run": 5884,
        "registration": candidate.REG,
        "source": LOCK,
        "model": "gemma",
        "primary": signal.LOCK,
        "arms": score.plan.ARMS,
        "rules": score.plan.RULES,
        "sameTools": True,
        "columns": signal.COLUMNS,
        "axes": "R5874 score with one backbone. Signal fields use R5875 definition. The performance screen is diagnostic, not a second independent sample.",
    }, {**raw, **events, **{"signal_" + k: a for k, a in signal_path.items()}}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
