"""R8607. Same raw notices as the selective run, without targets."""

import rtm_repair_memodaygain_data as prior

REG = "6fb298a8e3b1dd9d94696015ab130bc4ddfa6ea1"
io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
NAMES = prior.NAMES
ARMS = ("learnedRTM", "learnedF", "retrained", "groupedDirect")
COLUMNS = ((0, 10, 22, 24), (0, 10, 22, 17))


def file(n, label):
    if n not in range(8607, 8614) or label != NAMES[n - 8607]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayjoule-{label}.json"


def read(n):
    if n not in range(8607, 8614):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8607]), PINS[n])


def report():
    inputs = prior.read(8600)
    return {
        "run": 8607,
        "registration": REG,
        "sources": [PINS[8600]],
        "arms": ARMS,
        "layout": "Raw prompts and regions. No day choices or test labels in raw text.",
    }, {k: inputs[k] for k in ("prompts", "places", "marked", "other")}


if __name__ == "__main__":
    io.save(file(8607, "data"), *report())
