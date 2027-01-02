"""R7219. Charge each calibration pair to the same sixteen target histories."""

import numpy as np
import rtm_repair_repeatstop_policy as stop

io, PINS, old = stop.io, stop.PINS, stop.old
REG = "20a27837e2fde6b9b17b96bf6ffae6c6d5105168"
SIZES = (0, 1, 2, 4, 8, 16)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-pricecal-{label}.json"


DEST = file(7219, "policy")


def calibrate(rates):
    if (
        rates.shape != (5,)
        or not ((rates >= 0) & (rates < 1)).all()
        or rates.max() == 0
    ):
        raise ValueError("Invalid controlled mismatch law")
    dist = np.zeros((5, 17))
    dist[:, 0] = 1
    mass = []
    for n in range(17):
        if n in SIZES:
            mass.append(dist.copy())
        if n < 16:
            dist = (
                dist * (1 - rates[:, None]) + np.roll(dist, 1, axis=1) * rates[:, None]
            )
    mass = np.stack(mass)
    denom = mass.sum(axis=1)
    numer = np.einsum("nck,c->nk", mass, old.cal.GRID)
    estimate = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
    return mass, estimate


def paths(q, matches, rates):
    mass, estimate = calibrate(rates)
    decisions = []
    for c in estimate:
        # The trusted column is the only one used by the stopping rule.
        archive = old.states(q, matches, np.stack([c, c]))
        cuts = stop.choose(q, c, matches, archive)
        decisions.append([cuts[k][..., 1, :] for k in ("calls", "state")])
    calls, state = np.stack(decisions, axis=1)
    return {"calls": calls, "state": state, "mass": mass, "estimate": estimate}


def report():
    f = io.load(stop.src.DEST, PINS[7207])
    calibration = io.load(old.cal.DEST, PINS[7159])
    previous = io.load(stop.DEST, PINS[7210])
    # Actual calibration responses have the same verified sign law in every slot.
    rates = old.cal.event_rates(calibration["matches"])[1, 0]
    frozen = paths(f["q"], f["matches"], rates)
    if not all(
        np.array_equal(frozen[k][-1], previous[k][..., 1, :])
        for k in ("calls", "state")
    ):
        raise ValueError("Original full calibration policy changed")
    return {
        "run": 7219,
        "registration": REG,
        "sources": [PINS[n] for n in (7159, 7207, 7210)],
        "sizes": SIZES,
        "layout": "Number of independent known-label pairs charged to a single batch of sixteen target slots. Each pair costs two calls. No observation at N=0 gives a persistence estimate of one half. Impossible counts receive zero weight.",
    }, frozen


if __name__ == "__main__":
    io.save(DEST, *report())
