"""R6246. Apply the original transition calculation to the corrected inspection plan."""

import rtm_repair_timing_correct as source
import rtm_repair_timing_kernel as original

io = original.io
PINS = original.PINS
REG = source.REG
DEST = original.train.data.file(6246, "timing-transition")


def report():
    return original.report_for(6246, REG, source, 6245)


if __name__ == "__main__":
    io.save(DEST, *report())
