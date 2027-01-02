"""R6769. Compare the frozen mixture decisions with live library targets."""

import numpy as np
import rtm_repair_mixtrust_tune as src
import rtm_repair_switchboard_grade as grade

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6769, "score")
FREEZE = "83687d7538f67382ed7c58c9f9c26b9e7e24f767"
PIN = "f011a2d9549c5e07f7484cf5c3a6f80b07a69a38a1223667593db3a7df455869"


def score(w, u):
    ref = u["codes"][2, 3]
    g = grade.grade(w, u, {"bad": ref, "fixed": ref})
    family = np.arange(6)[:, None, None, None]

    def hits(pred):
        return np.stack(
            [
                g["catalog"][family, w["variant"][..., None], v] == g["target"]
                for v in pred
            ]
        )

    return {k: g[k] for k in ("key", "catalog", "target")} | {
        "exact": hits(u["choice"]),
        "bad": hits(u["badChoice"]),
        "fixed": hits(u["fixedChoice"]),
    }


def report():
    if PIN != PINS[6768]:
        raise ValueError("Altered held actions")
    w = io.load(src.file(6767, "data"), PINS[6767])
    u = io.load(src.file(6768, "predict"), PIN)
    unpack = src.old.prev.unpack
    rows = [score(unpack(w, j), unpack(u, j)) for j in range(2)]
    return {
        "run": 6769,
        "registration": REG,
        "sources": [PINS[k] for k in (6767, 6768)],
        "freeze": PIN,
        "commit": FREEZE,
        "readers": src.NAMES,
        "liveTargets": 138240,
        "layout": "Panel, reader, environment, library, path, time, service. Compare complete response strings under the unperturbed configuration. Fixed replays corrected receipt histories.",
    }, {k: np.stack([x[k] for x in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
