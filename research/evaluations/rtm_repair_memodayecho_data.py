"""R8497. Transfer the frozen veto to streams with a fallible third diagnostic."""

import rtm_repair_memodaythird_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
NAMES, FIELDS, panel, attenuation = (
    first.NAMES,
    first.FIELDS,
    first.panel,
    first.attenuation,
)
REG = "96b7f0e2d926d9cf4b16df8bf357e4e17f74eb98"
TEST = (849703, *first.TEST[1:])


def file(n, label):
    if n not in range(8497, 8504) or label != NAMES[n - 8497]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayecho-{label}.json"


def read(n):
    if n not in range(8497, 8504):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8497]), PINS[n])


HISTORICAL = (8476, 8478, 8479, 8481, 8483, 8485, 8486, 8488)


def report():
    import rtm_repair_memodayveto_data as prior

    original = prior.read(8490)
    info, d = first.prepare(TEST, 8497, REG)
    info["sources"].append(PINS[8490])
    info["layout"] += (
        " Only expected gain is queried. Frozen R8490 coefficients and training support. Unknown per-query replay, known probability 0.5."
    )
    return info, dict(d, weights=original["weights"], fitCounts=original["fitCounts"])


if __name__ == "__main__":
    io.save(file(8497, "data"), *report())
