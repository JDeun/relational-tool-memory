"""R8630–32. Matched reread counts from the frozen new transfer panel."""

import rtm_repair_memodayteach_data as prior

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "a35498dab21829e05ec72c6aaaccd5e4f7296957"
NAMES = ("policy", "score", "verify")
ARMS = (
    "internal",
    "gateOrder",
    "direct",
    "random",
    "hardOrder",
    "disagreement",
    "first",
    "matchedDirect",
    "all",
    "allDirect",
)


def file(n, label):
    if n not in range(8630, 8633) or NAMES[n - 8630] != label:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrefer-{label}.json"


def read(n):
    if n not in range(8630, 8633):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8630]), PINS[n])
