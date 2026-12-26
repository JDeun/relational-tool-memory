"""R7207. Inspect new function outputs with the fixed seven policies."""

import rtm_repair_repeatlate_policy as panel
from rtm_repair_latetrust_policy import POLICIES, old, transfer

REG, io, PINS, READERS = panel.REG, panel.io, panel.PINS, panel.READERS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-repeattrust-{label}.json"


DEST = file(7207, "policy")


def report():
    from rtm_repair_repeatlate_tools import execute

    d = io.load(panel.src.DEST, PINS[7201])
    f = io.load(panel.DEST, PINS[7204])
    alpha = io.load(old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(old.cal.DEST, PINS[7159])["estimate"]
    return {
        "run": 7207,
        "registration": REG,
        "sources": [PINS[n] for n in (7126, 7159, 7201, 7204)],
        "policies": POLICIES,
        "readers": READERS,
        "layout": "Same conditional corrections as R7162 with different archive inputs. The fixed state-specific reader bank is from R7204. No ticket target is visible.",
    }, transfer(d, f, alpha, estimate, execute)


if __name__ == "__main__":
    io.save(DEST, *report())
