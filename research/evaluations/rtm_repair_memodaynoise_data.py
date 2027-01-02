"""R8651–53. Sensitivity to an erroneous diagnostic source."""

import rtm_repair_memodayboth_data as prior

REG = "46529f8bfdd83b3e6d825c33c416649a6b9761b4"
io, PINS = prior.io, prior.PINS
NAMES = ("policy", "score", "verify")
ARMS = (
    "internalProtected",
    "lexicalProtected",
    "internalOwn",
    "lexicalOwn",
    "internalAll",
    "lexicalAll",
    "internal",
    "lexical",
)
PROB = (0.0, 0.125, 0.25, 0.5, 1.0)


def file(n, label):
    if n not in range(8651, 8654) or label != NAMES[n - 8651]:
        raise ValueError("Unexpected noise run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaynoise-{label}.json"


def read(n):
    if n not in range(8651, 8654):
        raise ValueError("Unexpected noise run")
    return io.load(file(n, NAMES[n - 8651]), PINS[n])
