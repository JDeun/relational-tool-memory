"""R6378. Hide the mechanism class, use equal prior mass per class."""

import rtm_repair_cause_limit as limit

DEST = limit.support.file(6378, "mixed")


def report():
    meta, raw = limit.calculate(6378, True)
    rates = raw["rate"][:, 0]
    diff = rates[-1] - rates[1:3].max(0)
    raw.update(
        difference=diff,
        passed=(diff[0] >= 0.005 - 1e-12) & (diff[1:].min() >= -0.01 - 1e-12),
    )
    return meta, raw


if __name__ == "__main__":
    limit.io.save(DEST, *report())
