"""R8511. Fix the diagnostic budget before choosing between two competing sources."""

import rtm_repair_memodaythird_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
NAMES, FIELDS, panel, attenuation = (
    first.NAMES,
    first.FIELDS,
    first.panel,
    first.attenuation,
)
REG = "fd6bd036e936cb9f08a4e8fc5a0032470dc8eaa3"
TEST = (851103, *first.TEST[1:])


def file(n, label):
    if n not in range(8511, 8518) or label != NAMES[n - 8511]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayroute-{label}.json"


def read(n):
    if n not in range(8511, 8518):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8511]), PINS[n])


HISTORICAL = (8476, 8478, 8479, 8481, 8483, 8485, 8486, 8488)


def report():
    import rtm_repair_memodayveto_data as prior

    original = prior.read(8490)
    info, d = first.prepare(TEST, 8511, REG)
    info["sources"].append(PINS[8490])
    info["layout"] += (
        " Only expected gain is queried. Frozen R8490 coefficients and training support. Two complementary tools share a hidden regime per quartet. Neither source states nor third receipts supplied."
    )
    return info, dict(d, weights=original["weights"], fitCounts=original["fitCounts"])


if __name__ == "__main__":
    io.save(file(8511, "data"), *report())
