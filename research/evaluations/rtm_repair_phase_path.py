"""R6251. Apply the locked choices unchanged across the sixteen schedules."""

import rtm_repair_phase_design as design

timing = design.timing
io = design.io
PINS = design.PINS
DEST = timing.train.data.file(6251, "phase-path")


def report():
    windows = io.load(design.DEST, PINS[6250])["windows"].tolist()
    meta, out = timing.path.report_for(
        6251, design.REG, timing.replay.source, 6246, windows
    )
    meta["sources"].append(PINS[6250])
    return meta, out


if __name__ == "__main__":
    io.save(DEST, *report())
