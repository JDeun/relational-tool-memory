"""R6734. Evaluate the scoped and general fan-out claims separately."""

import numpy as np
import rtm_repair_fanout_paths as paths

src = paths.src
io, PINS = src.io, src.PINS
DEST = src.file(6734, "decision")


def decide(primary, band, stress):
    if (
        primary.shape != (7,)
        or band.shape != (2, 7)
        or stress.shape != (2, 4)
        or not all(np.isfinite(a).all() for a in (primary, band, stress))
        or (band[0] > band[1]).any()
    ):
        raise ValueError("Invalid screening data")
    check = primary >= np.array([-0.005, 0.2, -0.01, -0.01, -0.01, -0.01, 0.01])
    positive = band[0, [1, 6]] > 0
    protect = stress >= -0.01
    scoped = check.all() and positive.all()
    return {
        "check": check,
        "positive": positive,
        "protect": protect,
        "scoped": np.asarray(scoped),
        "general": np.asarray(scoped and protect.all()),
    }


def report():
    z = io.load(paths.DEST, PINS[6733])
    main = z["primary"].mean((-1, -2))
    stress = z["stress"].mean((-1, -2))
    return {
        "run": 6734,
        "registration": src.REG,
        "freeze": PINS[6730],
        "sources": [PINS[6730], PINS[6733]],
        "layout": "Point gates in R6733 contrast order. Positive lower bounds for share and equal-size comparisons. Stress protections by baseline and changed scenario. No language model tested here.",
    }, {"primary": main, "stress": stress, **decide(main, z["interval"], stress)}


if __name__ == "__main__":
    io.save(DEST, *report())
