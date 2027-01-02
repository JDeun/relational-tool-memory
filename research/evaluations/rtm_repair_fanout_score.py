"""R6731. Score sealed maps against exact library strings in both panels."""

import numpy as np
import rtm_repair_fanout_predict as pred
import rtm_repair_switchboard_grade as grade

src = pred.src
io, PINS = src.io, src.PINS
DEST = src.file(6731, "score")
FREEZE = "092e56b205f8a69baaec8fcd5a0a255990813a78"


def score(w, u):
    # The R6724 grader also verifies the previous joint method. Use its own
    # unchanged predictions there, then score all new readers on those targets.
    ref = u["codes"][2, 3]
    z = grade.grade(w, u, {"bad": ref, "fixed": ref})
    family = np.arange(6)[:, None, None, None]

    def match(codes):
        return np.stack(
            [
                z["catalog"][family, w["variant"][..., None], x] == z["target"]
                for x in codes
            ]
        )

    return {k: z[k] for k in ("catalog", "target", "key")} | {
        "exact": np.concatenate((z["exact"][2], match(u["large"])), 0),
        "fixed": match(u["fixed"]),
        "bad": match(u["bad"]),
    }


def report():
    a = io.load(src.DEST, PINS[6729])
    b = io.load(pred.DEST, PINS[6730])
    out = [score(src.unpack(a, j), src.unpack(b, j)) for j in (0, 1)]
    return {
        "run": 6731,
        "registration": src.REG,
        "freeze": PINS[6730],
        "commit": FREEZE,
        "sources": [PINS[n] for n in (6729, 6730)],
        "liveTargets": 138240,
        "readers": (*pred.policy.READERS, "uniform", "structured"),
        "layout": "One set of unperturbed target responses per panel, scenario, family, path, time, service. Exact adds reader after panel. Bad and fixed are for the two larger filters only.",
    }, {k: np.stack([x[k] for x in out]) for k in out[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
