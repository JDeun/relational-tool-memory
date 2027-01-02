"""R6682. Predeclared rejection screen for the crossed transfer test."""

import numpy as np
import rtm_repair_crossbody_paths as paths

score = paths.score
data = paths.data
PINS = data.PINS
io = data.io
DEST = data.file(6682, "decision")


def decide(fresh, correct, ordinary):
    if (
        fresh.shape != (2, 2, 4, 7, 4, 2, 4)
        or correct.shape != (2, 2, 2, 2)
        or ordinary.shape != (2, 4)
        or not all(np.isfinite(y).all() for y in (fresh, correct, ordinary))
        or (fresh < 0).any()
        or (fresh > 1).any()
        or not np.isin(correct, np.arange(5)).all()
        or not np.isin(ordinary, np.arange(25)).all()
    ):
        raise ValueError("Invalid metrics")
    v = fresh[:, :, 0]
    candidate = v[:, :, 1]
    ext = v[:, :, 2:6, ..., 0].max(2)
    rivals = np.stack([v[:, :, 0, ..., 0], ext, v[:, :, 6, ..., 0]], axis=-1)
    gap = candidate[..., 0, None] - rivals
    passes = np.concatenate(
        [
            gap >= np.array([0.03, 0.01, 0.01]) - 1e-12,
            candidate[..., 1, None] <= 0.01 + 1e-12,
        ],
        -1,
    )
    gate = (correct[:, 0] >= 3).all((1, 2))
    safe = ordinary[:, 0] == 0
    ready = passes[:, :, :2].all((1, 2, 3, 4)) & gate & safe
    return {
        "lead": gap,
        "pass": passes,
        "intentPass": gate,
        "generalPass": safe,
        "modelPass": ready,
        "screen": np.asarray(ready.all()),
    }


def report():
    u = io.load(score.DEST, PINS[6678])
    a = io.load(data.DEST, PINS[6672])
    z = io.load(score.policy.DEST, PINS[6677])
    audit = io.load(data.file(6679, "verify"), PINS[6679])
    np.testing.assert_array_equal(z["ordinary"], audit["ordinary"])
    p = io.load(paths.DEST, PINS[6681])["center"]
    v = io.load(data.file(6680, "frontier"), PINS[6680])
    marks = decide(u["fresh"], u["correct"], u["ordinary"])
    eligible = (a["family"] != 4) & (a["language"] == 0)
    sort = z["active"][1, 1, 4, 1] & eligible
    tangent = u["fresh"][:, :, 0, 1, :2, :, 0] - u["fresh"][:, :, 0, 4, :2, :, 0]
    predictions = np.array(
        [p[:, 6].mean() > 0, (tangent < 0.01 - 1e-12).any(), sort.any()]
    )
    return {
        "run": 6682,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6672, 6677, 6678, 6679, 6680, 6681)],
        "layout": "Lead versus off, best fixed direct and no history. Pass adds literal preservation. Screen covers strong and irregular for both seeds, models and populations plus gate accuracy and general inactivity. Predictions are mean loss reduction, shared tangent target failure in some mandatory cell and inappropriate activation on a non-Pygments English sort question. Equal-loss gaps conditional on the post hoc menu.",
    }, {
        **marks,
        "sortOther": sort,
        "predictions": predictions,
        "gapBySubset": v["gap"][..., 0].mean((1, 3)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
