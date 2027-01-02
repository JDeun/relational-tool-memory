"""R7204. Freeze the same clean and four-state readouts on the new panel."""

import rtm_repair_repeatlate_data as src
from rtm_repair_latepair_policy import CLEAN, DIRECT, METHODS, READERS, panel_results

REG, io, PINS = src.REG, src.io, src.PINS
DEST = src.file(7204, "policy")


def report():
    data = io.load(src.DEST, PINS[7201])
    raws = (
        io.load(src.file(7202 + j, name), PINS[7202 + j])
        for j, name in enumerate(src.MODELS)
    )
    return {
        "run": 7204,
        "registration": REG,
        "sources": [PINS[n] for n in (7201, 7202, 7203)],
        "readers": READERS,
        "methods": METHODS,
        "direct": DIRECT,
        "cleanDirect": CLEAN,
        "layout": "50 prior clean readers plus 68 readers at clean orientation. The four-state bank has 60 direct and 8 internal readers. No ticket answer enters the choices. Checks are max absolute deviations then changed counts for original local, restore, bypass and new local/restore.",
    }, panel_results(data, raws)


if __name__ == "__main__":
    io.save(DEST, *report())
