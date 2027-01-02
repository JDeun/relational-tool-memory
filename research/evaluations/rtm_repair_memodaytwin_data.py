"""R8709–12. Compare two records that can fail independently or together."""

import rtm_repair_memodayfocus_data as prior

REG = "c8ffa92b504aa64623ad5b824d97aaef93ed3ea4"
io, PINS = prior.io, prior.PINS
NAMES = ("policy", "observe", "score", "verify")
ARMS = (
    "consistent",
    "random",
    "noCheck",
    "useA",
    "originalA",
    "matched",
    "text1",
    "hidden001",
    "alwaysCarrier",
    "off",
    "scores",
)
SEED = 870901


def file(n, label):
    if n not in range(8709, 8713) or NAMES[n - 8709] != label:
        raise ValueError("Unknown paired record experiment")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytwin-{label}.json"


def read(n):
    if n not in range(8709, 8713):
        raise ValueError("Unknown paired record run")
    return io.load(file(n, NAMES[n - 8709]), PINS[n])
