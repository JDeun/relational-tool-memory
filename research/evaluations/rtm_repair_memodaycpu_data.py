"""R8654–56. CPU-only character readout with the same two SQL observations."""

import rtm_repair_memodayboth_data as prior

REG = "ec28bcbc65bd8979737299f7527f831507526ae9"
io, PINS = prior.io, prior.PINS
NAMES = ("run", "score", "verify")
REPEATS = 11
WARMUPS = 4


def file(n, label):
    if n not in range(8654, 8657) or NAMES[n - 8654] != label:
        raise ValueError("Unknown CPU comparison")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycpu-{label}.json"


def read(n):
    if n not in range(8654, 8657):
        raise ValueError("Unknown CPU run")
    return io.load(file(n, NAMES[n - 8654]), PINS[n])
