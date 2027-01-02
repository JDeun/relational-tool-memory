"""R8483. Fresh accounts for a fixed replication of R8476."""

import rtm_repair_memodaythird_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
NAMES, FIELDS, panel, attenuation = (
    first.NAMES,
    first.FIELDS,
    first.panel,
    first.attenuation,
)
REG = "eccea3037a607513a4f0e98463d2f9da920c796e"
TEST = (848303, *first.TEST[1:])


def file(n, label):
    if n not in range(8483, 8490) or label != NAMES[n - 8483]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrepeat-{label}.json"


def read(n):
    if n not in range(8483, 8490):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8483]), PINS[n])


def report():
    return first.prepare(TEST, 8483, REG)


if __name__ == "__main__":
    io.save(file(8483, "data"), *report())
