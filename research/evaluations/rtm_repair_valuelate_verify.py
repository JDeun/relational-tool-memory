"""R7230. Check all physical measurements and independent counts."""

import rtm_repair_valuelate_score as score
from rtm_repair_latepair_verify import panel_results

p, io, PINS, src = score.p, score.io, score.PINS, score.src
DEST = src.file(7230, "verify")


def report():
    data = io.load(src.DEST, PINS[7225])
    fixed = io.load(p.DEST, PINS[7228])
    result = io.load(score.DEST, PINS[7229])
    raws = (
        io.load(src.file(7226 + j, name), PINS[7226 + j])
        for j, name in enumerate(src.MODELS)
    )
    return {
        "run": 7230,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(7225, 7230)],
        "layout": "Rebuilt all 44 interventions, both sets of signed decisions, restoration and leave-one-tool-out selection.",
    }, panel_results(data, fixed, result, raws)


if __name__ == "__main__":
    io.save(DEST, *report())
