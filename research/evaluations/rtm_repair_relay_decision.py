"""R6759. Numerical relay checks and necessary headroom for this probe only."""

import numpy as np
import rtm_repair_relay_bound as probe
import rtm_repair_relay_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6759, "decision")


def decide(passed, direction, median, bound):
    if (
        passed.shape != (2,)
        or passed.dtype.kind != "b"
        or direction.shape != (2,)
        or direction.dtype.kind not in "iu"
        or not np.isin(direction, np.arange(49)).all()
        or median.shape != (2,)
        or not np.isfinite(median).all()
        or (median < 0).any()
        or bound.shape != (2, 3)
        or not np.isfinite(bound).all()
        or (bound < 0).any()
        or (bound > probe.SPAN).any()
    ):
        raise ValueError("Invalid relay verification or bound panel")
    checks = np.stack((passed, direction >= 36, median >= 0.001), -1)
    path = checks.all(-1)
    headroom = bound >= 0.01
    model = path & headroom.all(-1)
    return {
        "check": checks,
        "pathPass": path,
        "boundPass": headroom,
        "modelPass": model,
        "screen": np.asarray(model.all()),
        "predictions": np.array(
            [passed.all(), checks[:, 1].all(), (~headroom[:, 2]).any()]
        ),
    }


def report():
    verify = io.load(src.file(6757, "verify"), PINS[6757])
    evidence = io.load(probe.DEST, PINS[6758])
    outcomes = decide(
        verify["passed"], verify["direction"], evidence["median"], evidence["bound"]
    )
    return {
        "run": 6759,
        "registration": REG,
        "sources": [PINS[k] for k in (6757, 6758)],
        "models": probe.MODELS,
        "controls": probe.CONTROLS,
        "layout": (
            "Check by model for live replay plus restoration, attention direction "
            "on at least 36 of 48 displays and median margin gap >= 0.001. "
            "PathPass requires all three. BoundPass tests at least 0.01 potential "
            "advantage over each control. ModelPass also requires PathPass. "
            "Screen requires both models. Predictions test live replay and "
            "restoration in both, direction in both, then fixed-attention "
            "headroom below 0.01 for at least one. These necessary conditions "
            "apply only to the tested directions, amplitudes and prompts. They "
            "do not establish a realized gain or rule out a trained variant."
        ),
    }, outcomes


if __name__ == "__main__":
    io.save(DEST, *report())
