"""R7206. Check all physical measurements and independent counts."""

import rtm_repair_repeatlate_score as score
from rtm_repair_latepair_verify import panel_results

p, io, PINS, src = score.p, score.io, score.PINS, score.src
DEST = src.file(7206, "verify")


def report():
    data = io.load(src.DEST, PINS[7201])
    fixed = io.load(p.DEST, PINS[7204])
    result = io.load(score.DEST, PINS[7205])
    raws = (
        io.load(src.file(7202 + j, name), PINS[7202 + j])
        for j, name in enumerate(src.MODELS)
    )
    return {
        "run": 7206,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(7201, 7206)],
        "layout": "Rebuilt all 44 interventions, both sets of signed decisions, restoration and leave-one-tool-out selection.",
    }, panel_results(data, fixed, result, raws)


if __name__ == "__main__":
    io.save(DEST, *report())
