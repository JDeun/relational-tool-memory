"""R6247. Apply the original replay calculation to the corrected inspection plan."""

import rtm_repair_timing_path as original
import rtm_repair_timing_transition as source

io = original.io
PINS = original.PINS
REG = source.REG
DEST = original.train.data.file(6247, "timing-replay")


def report():
    return original.report_for(6247, REG, source, 6246)


if __name__ == "__main__":
    io.save(DEST, *report())
