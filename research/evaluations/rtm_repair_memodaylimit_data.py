"""R8591/92. Diagnostic upper bounds, never a deployable decision policy."""

import rtm_repair_memodayselect_data as prior

REG = "763e04d808ba70c0a655af2467530cb9e27357a7"
io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
NAMES = ("score", "verify")


def file(n, label):
    if n not in (8591, 8592) or label != NAMES[n - 8591]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylimit-{label}.json"


def read(n):
    if n not in (8591, 8592):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8591]), PINS[n])
