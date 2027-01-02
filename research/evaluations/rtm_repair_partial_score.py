"""R6762. Query the live library targets after the six readers have been frozen."""

import numpy as np
import rtm_repair_partial_data as src
import rtm_repair_switchboard_grade as grade

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6762, "score")
FREEZE = "3dd09732774ff76d690bba701340047c2a86daf3"
PIN = "1b9a32b96e16b361303a607ae38b1d00f07d1b9bd1faa93efe60812bb5a0c45c"


def score(w, u):
    reference = u["codes"][2, 3]
    r = grade.grade(w, u, {"bad": reference, "fixed": reference})
    index = np.arange(6)[:, None, None, None]

    def hits(rows):
        return np.stack(
            [
                r["catalog"][index, w["variant"][..., None], v] == r["target"]
                for v in rows
            ]
        )

    controls = np.concatenate((u["new"], u["codes"][2, 1:2], u["large"]), 0)
    exact = hits(controls)
    np.testing.assert_array_equal(exact[3], r["exact"][2, 1])
    return {k: r[k] for k in ("catalog", "target", "key")} | {
        "exact": exact,
        "bad": hits(u["bad"]),
        "fixed": hits(u["fixed"]),
    }


def report():
    if PINS[6761] != PIN:
        raise ValueError("Changed pre-target predictions")
    w = io.load(src.DEST, PINS[6760])
    u = io.load(src.file(6761, "predict"), PIN)
    return {
        "run": 6762,
        "registration": REG,
        "freeze": PIN,
        "commit": FREEZE,
        "sources": [PINS[k] for k in (6760, 6761)],
        "readers": src.READERS,
        "liveTargets": 69120,
        "layout": "One live unperturbed request per scenario, library, path, time and service. Exact match compares complete returned strings. Bad and fixed use the three 625-state methods only.",
    }, score(w, u)


if __name__ == "__main__":
    io.save(DEST, *report())
