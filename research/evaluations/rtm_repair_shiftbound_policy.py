"""R7258. Fix matched vote differences and state weights before seeing answers."""

import numpy as np
import rtm_repair_onebound_policy as previous
import rtm_repair_queryshift_data as src
import rtm_repair_valuegrid_policy as grid

io, PINS = src.io, src.PINS
REG = "c68752608110df948a558a929505ee95a5a07dc3"
SOURCES = (7160, 7231, 7252, 7255)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-shiftbound-{label}.json"


DEST = file(7258, "policy")


def inputs():
    import rtm_repair_queryshift_policy as p

    index = io.load(src.DEST, PINS[7252])["index"]
    bank = io.load(p.DEST, PINS[7255])["bank"]
    state = io.load(grid.DEST, PINS[7231])["stopState"][..., 1, :]
    mass = io.load(grid.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    return index, bank, state, mass


def freeze(route, bank, state, mass):
    if (
        route.shape != (128, 2)
        or route.dtype.kind not in "iu"
        or not np.isin(route[:, 0], range(8)).all()
        or not np.isin(route[:, 1], (0, 1)).all()
        or bank.shape != (2, 4, 395, 128)
        or not np.isin(bank, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected group and language routes and 395 readers")
    bank = bank.astype(np.int8, copy=False)
    diff, weight = previous.contrast(
        route, bank[:, :, :68], bank[:, :, 68:149], state, mass
    )
    added = (bank[:, :, 150:151] - bank[:, :, 152:]).swapaxes(2, 3)
    return {"diff": diff, "added": added, "weight": weight}


def report():
    index, *args = inputs()
    return {
        "run": 7258,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "gains": previous.PAIRS,
        "layout": "Internal minus matched direct votes by model, state, ticket and original action or added comparator. Added comparator j uses reader 152+j. Weight is the selected-inspection probability per state and ticket.",
    }, freeze(index[:, :2], *args)


if __name__ == "__main__":
    io.save(DEST, *report())
