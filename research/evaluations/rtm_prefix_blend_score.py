"""R5877. Reuse frozen input signals externally under the same inspection rules."""

import numpy as np
import rtm_prefix_blend as blend
import rtm_prefix_locks as locks
import rtm_prefix_score as score

LOCK = locks.PINS.get(5876)
PRIMARY = locks.PINS.get(5874)
io = score.io
DEST = score.plan.data.file(5877, "blend-score")


def report():
    v = io.load(blend.DEST, LOCK)
    primary = io.load(score.DEST, PRIMARY)
    initial = io.load(score.plan.DEST, score.LOCK)
    np.testing.assert_array_equal(v["prob"][:, :2], initial["prob"][:, :2])
    np.testing.assert_array_equal(v["mask"][:, :, :2], initial["mask"][:, :, :2])
    for i in range(2):
        np.testing.assert_array_equal(
            v["mask"][i, 0], score.plan.inspect.plan(v["prob"][i])["mask"]
        )
    np.testing.assert_array_equal(v["mask"][:, 1], initial["mask"][:, 1, :4])
    events = score.trial.execute(
        v["mask"].reshape(-1, 2, 48), source=score.plan.data, digest=score.OBS
    )
    for k in ("truth", "targets"):
        np.testing.assert_array_equal(events[k], primary[k])
    raw = score.aggregate(v, events, single_draws=False)
    for k in ("tool", "mean", "before", "count"):
        np.testing.assert_array_equal(raw[k][:, :, :2], primary[k][:, :, :2])
    return {
        "run": 5877,
        "registration": blend.REG,
        "source": LOCK,
        "primary": PRIMARY,
        "arms": blend.ARMS,
        "rules": score.plan.RULES,
        "models": score.plan.MODELS,
        "mean": raw["mean"].tolist(),
        "axes": "same as primary without single draws. pass = internal beats comparator. logitMix uses a second pass and is diagnostic only.",
    }, {**raw, **events}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
