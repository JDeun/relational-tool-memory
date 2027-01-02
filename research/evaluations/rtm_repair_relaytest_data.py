"""R6948. Fresh bilingual operations for intermediate readback."""

import rtm_repair_canary_data as base

io, PINS, MODELS = base.io, base.PINS, base.MODELS
REG = "5f509644d4f56b7c7ca9e3dd31dcd293fd561ab4"
SEED = 694803
METHODS = (
    "project",
    "single",
    "add",
    "third_off",
    "blank",
    "damage",
    "reference",
    "explicit",
    "explicit_off",
    "explicit_blank",
    "route",
    "lexical",
    "strong",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-relaytest-{label}.json"


DEST = file(6948, "data")


def keys():
    return base.keys(SEED)


def report():
    import rtm_repair_relaytest_tools as tools
    from rtm_repair_relaytest_en import EN
    from rtm_repair_relaytest_ko import KO

    meta, data = base.panel(EN, KO, tools, SEED)
    meta.update(run=6948, registration=REG, methods=METHODS)
    return meta, data


if __name__ == "__main__":
    io.save(DEST, *report())
