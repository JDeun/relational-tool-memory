"""R8750–52. Score both sides of a counterfactual prefix."""

import rtm_repair_memodaybranch_data as prior

REG = "445ceae7c54e4d9baa6c9ea7b05039fd30aa5dea"
PINS, io = prior.PINS, prior.io
ARMS = ("copy", "symmetricCopy", "explicit", "symmetricExplicit", "off")
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(8750, 8753) or label != NAMES[n - 8750]:
        raise ValueError("Invalid source contrast round")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydifference-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8750]), PINS[n])
