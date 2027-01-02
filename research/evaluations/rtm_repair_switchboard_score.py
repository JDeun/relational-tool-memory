"""R6724. Open the held targets only after all four decisions are sealed."""

import rtm_repair_switchboard_data as src
import rtm_repair_switchboard_grade as grade

io, PINS = src.io, src.PINS
DEST = src.file(6724, "score")
FREEZE = "844e43ceb3a3cc7a74da9c40dc068bd79586fee1"


def report():
    w = io.load(src.DEST, PINS[6721])
    u = io.load(src.file(6722, "policy"), PINS[6722])
    r = io.load(src.file(6723, "revise"), PINS[6723])
    values = grade.grade(w, u, r)
    return {
        "run": 6724,
        "registration": src.REG,
        "freeze": PINS[6723],
        "commit": FREEZE,
        "sources": [PINS[k] for k in (6721, 6722, 6723)],
        "calls": {
            "auditedInputs": 96,
            "referenceTarget": 96,
            "liveTarget": int(values["target"].size),
        },
        "layout": "Held output strings by scenario, family, path, time and service. Exact match adds policy and reader. Bad and fixed match the same targets, conditional on purchases actually made.",
    }, values


if __name__ == "__main__":
    io.save(DEST, *report())
