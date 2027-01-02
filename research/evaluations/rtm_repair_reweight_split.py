"""R6422. New drift probabilities, same decisions and posterior prior."""

import numpy as np
import rtm_repair_reweight_reverse as reverse
from rtm_repair_focus_audit import hit, resolved

score = reverse.score
io = score.io
PINS = score.PINS
DEST = score.data.file(6422, "split")
GRID = np.array([2, 7, 13, 18, 22, 27, 33, 38]) / 40


def independent(end, n):
    rates = []
    for r in GRID:
        values = (1 - r) * end[:, :, :, 0] + r * end[:, :, :, 1]
        rates.append(np.einsum("mshjac,j->mshac", values, resolved(hit(r), n)))
    return np.stack(rates, 3)


def report():
    original = io.load(score.DEST, PINS[6419])
    paired = io.load(reverse.DEST, PINS[6421])
    if np.intersect1d(GRID, original["grid"]).size:
        raise ValueError("Population overlap")
    rates = []
    for n in score.history.COUNTS:
        end = original[f"ends{n}"]
        shift = score.integrate(end, n, GRID)
        np.testing.assert_allclose(shift, independent(end, n), atol=1e-12, rtol=0)
        rates.append(shift)
    rate = np.stack(rates, 3)
    checks = {**score.gates(rate), **reverse.compare(rate)}
    main = score.history.COUNTS.index(32)
    changes = (original["changeChecks"] & checks["changeChecks"])[:, :, main].all(
        (0, 1, 3)
    )
    single = (original["checks"] & checks["checks"])[:, :, main].all()
    two = (paired["pairedChecks"] & checks["pairedChecks"])[:, :, main].all()
    return {
        "run": 6422,
        "registration": score.data.REG,
        "sources": [PINS[6419], PINS[6421]],
        "layout": "New drift grid reweights the original endpoint rates only. Adopt requires both models, both seeds and both grids for n=32. Gates in order continuous interpretation only, continuous plus new inspection, single internal gain and paired read.",
    }, {"grid": GRID, "rate": rate, "adopt": np.r_[changes, single, two], **checks}


if __name__ == "__main__":
    io.save(DEST, *report())
