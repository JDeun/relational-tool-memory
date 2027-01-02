"""Post-hoc decomposition of R8715, with no new data or fitting."""

import rtm_repair_memodaycoflip_data as co

REG = "f30443ad788dd90fddc16b531d9437f72c6dd197"
io, PINS, prior = co.io, co.PINS, co.prior
NAMES = ("policy", "verify")
INDEX = (0, 5, 6, 7, 8, 10)
ARMS = tuple(co.ARMS[i] for i in INDEX)


def file(n, label):
    if n not in (8717, 8718) or NAMES[n - 8717] != label:
        raise ValueError("Unknown explanatory analysis")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayattribution-{label}.json"
    )


def read(n):
    if n not in (8717, 8718):
        raise ValueError("Unknown analysis")
    return io.load(file(n, NAMES[n - 8717]), PINS[n])
