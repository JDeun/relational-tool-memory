"""R8504. Lock questions and old reader controls before source shifts."""

import rtm_repair_memodaythird_data as first

io, PINS, MODELS = first.io, first.PINS, first.MODELS
NAMES, FIELDS, panel, attenuation = (
    first.NAMES,
    first.FIELDS,
    first.panel,
    first.attenuation,
)
REG = "f92e856c95a7faa89fd224dc5a7b09c37a6792db"
TEST = (850403, *first.TEST[1:])


def file(n, label):
    if n not in range(8504, 8511) or label != NAMES[n - 8504]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymix-{label}.json"


def read(n):
    if n not in range(8504, 8511):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8504]), PINS[n])


HISTORICAL = (8476, 8478, 8479, 8481, 8483, 8485, 8486, 8488)


def report():
    import rtm_repair_memodayveto_data as prior

    original = prior.read(8490)
    info, d = first.prepare(TEST, 8504, REG)
    info["sources"].append(PINS[8490])
    info["layout"] += (
        " Only expected gain is queried. Frozen R8490 coefficients and training support. Shared reliability process per quartet. Neither source states nor third receipts supplied."
    )
    return info, dict(d, weights=original["weights"], fitCounts=original["fitCounts"])


if __name__ == "__main__":
    io.save(file(8504, "data"), *report())
