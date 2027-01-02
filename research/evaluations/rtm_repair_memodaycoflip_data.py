"""R8713–16. Preserve a relative relationship when past errors move together."""

import rtm_repair_memodayfocus_data as prior

REG = "afaf013fe486973fea996c0fe01144cfd182d7c9"
io, PINS = prior.io, prior.PINS
NAMES = ("policy", "observe", "score", "verify")
ARMS = (
    "adaptive",
    "onlyA",
    "random",
    "always",
    "noCheck",
    "matched",
    "text1",
    "hidden001",
    "alwaysCarrier",
    "off",
    "scores",
)
SHARING = (0.0, 1.0, 0.5, 0.9)


def file(n, label):
    if n not in range(8713, 8717) or NAMES[n - 8713] != label:
        raise ValueError("Unknown common-error study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycoflip-{label}.json"


def read(n):
    if n not in range(8713, 8717):
        raise ValueError("Unknown common-error run")
    return io.load(file(n, NAMES[n - 8713]), PINS[n])
