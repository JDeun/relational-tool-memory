"""R8621/22. Diagnostic bounds on a frozen two-slot scalar stopping rule."""

import rtm_repair_memodaystop_data as prior

REG = "56524754f71927e1de6960e726b9b417a617053d"
io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
NAMES = ("score", "verify")
SETS = (8604, 8618)


def file(n, label):
    if n not in (8621, 8622) or NAMES[n - 8621] != label:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycurve-{label}.json"


def read(n):
    if n not in (8621, 8622):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8621]), PINS[n])


def source(n):
    if n in (8600, 8601, 8604, 8605):
        return prior.previous.read(n)
    return prior.read(n)
