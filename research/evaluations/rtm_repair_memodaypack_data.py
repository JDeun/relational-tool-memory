"""R8593. Same raw notices as the selective run, without targets."""

import rtm_repair_memodayselect_data as prior

REG = "acd830608cdd6c260093a753e145e907159f731d"
io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
NAMES = prior.NAMES
ARMS = ("groupF", "splitF", "groupInternal", "splitInternal")


def file(n, label):
    if n not in range(8593, 8600) or label != NAMES[n - 8593]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypack-{label}.json"


def read(n):
    if n not in range(8593, 8600):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8593]), PINS[n])


def report():
    inputs = prior.read(8584)
    return {
        "run": 8593,
        "registration": REG,
        "sources": [PINS[8584]],
        "arms": ARMS,
        "layout": "Raw prompts and regions. Cued strings for the independent length check after actual measurement.",
    }, {k: inputs[k] for k in ("prompts", "places", "marked", "other")}


if __name__ == "__main__":
    io.save(file(8593, "data"), *report())
