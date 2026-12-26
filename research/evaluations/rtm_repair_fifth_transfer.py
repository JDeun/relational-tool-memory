"""R6322. Test fixed and audited priority rules against registered criteria."""

import numpy as np
import rtm_repair_fifth_depend as dep

io = dep.io
PINS = dep.PINS
DEST = dep.policy.file(6322, "transfer")


def checks(rates):
    avg = rates.mean(-1)
    rand, uncertain, _, fixed, _known, audited = np.moveaxis(avg, -1, 0)
    gain = audited - fixed
    tol = 1e-12
    old = np.stack(
        [(fixed >= rand - tol).all(-1), (fixed >= uncertain - 0.001 - tol).all(-1)], -1
    )
    new = np.stack(
        [
            gain[..., 3] >= 0.005 - tol,
            gain[..., 1] >= -0.002 - tol,
            (audited >= rand - tol).all(-1),
            gain.mean(-1) >= 0.002 - tol,
        ],
        -1,
    )
    return {
        "average": avg,
        "gain": gain,
        "old": old,
        "new": new,
        "fixed": old.all(-1),
        "audited": new.all(-1),
    }


def report():
    data = io.load(dep.DEST, PINS[6321])
    return {
        "run": 6322,
        "registration": dep.REG,
        "source": PINS[6321],
        "rules": dep.RULES,
        "layout": "Average over environments within model, seed and joint rate. Fixed transfer and 32-audit adoption checks retained separately.",
    }, checks(data["rates"])


if __name__ == "__main__":
    io.save(DEST, *report())
