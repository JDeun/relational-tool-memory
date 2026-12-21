"""R6435. Apply the preregistered change and unique-benefit thresholds."""

import numpy as np
import rtm_repair_priority_score as score

PINS = score.PINS
io = score.io
DEST = score.data.file(6435, "compare")


def compare(y):
    avg = y["avg"]
    main = avg[..., 0]
    gain = np.diff(main, axis=-1)
    repeat = y["same"][:, :, :, 0].mean(-1)
    drop = -np.diff(repeat, axis=-1)
    worst = np.stack(
        [np.diff(y[k][:, :, :, 0], axis=2).min(-1) for k in ("base", "shift")], 2
    )
    question = (
        (gain[..., 0].min(2) >= 0.005 - 1e-12)
        & (drop[..., 0] >= 0.05 - 1e-12)
        & (worst[..., 0].min(2) >= -0.005 - 1e-12)
    )
    center = (gain[..., 1].min(2) >= 0.005 - 1e-12) & (drop[..., 1] >= 0.05 - 1e-12)
    reads = avg[:, :, :, 1:]
    external = reads[..., 2:9].max(-1)
    external[..., 1] = external.max(-1)
    controls = np.stack([reads[..., 1], external, reads[..., 9:11].max(-1)], -1)
    margin = reads[..., 0, None] - controls
    unique = margin >= np.array([0.03, 0.01, 0.01]) - 1e-12
    adopted = np.r_[question.all(), center.all(), unique.all((0, 1, 2, 4))]
    return {
        "gain": gain,
        "repeat": repeat,
        "drop": drop,
        "worst": worst,
        "question": question,
        "center": center,
        "controls": controls,
        "margin": margin,
        "unique": unique,
        "adopted": adopted,
    }


def report():
    y = io.load(score.DEST, PINS[6434])
    return {
        "run": 6435,
        "registration": score.data.REG,
        "source": PINS[6434],
        "layout": "Adjacent changes from original to explicit and explicit to centered. Controls are inactive, best external, best matched. Centered external includes uncentered readers on explicit prompts. Adopted in order explicit wording, neutral subtraction, unique gain with explicit, unique gain with centered.",
    }, compare(y)


if __name__ == "__main__":
    io.save(DEST, *report())
