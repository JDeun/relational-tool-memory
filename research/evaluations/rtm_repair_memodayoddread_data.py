"""Registry for the signed score intervention on the matched captures."""

import rtm_regex_alert as io
import rtm_repair_memodaymatchedfit_data as prev
from rtm_prefix_locks import PINS

REG = "536b2a713c4d3fcdf7cfeb5356988a3f3696c69a"
NAMES = ("seal", "score", "verify")
ARMS = prev.ARMS


def file(n, label):
    if n not in range(9713, 9716) or label != NAMES[n - 9713]:
        raise ValueError("Invalid signed readout stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayoddread-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9713]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )
