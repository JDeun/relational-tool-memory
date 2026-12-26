"""Registry for cost-sensitive updates under off-grid replication rates."""

import rtm_regex_alert as io
import rtm_repair_memodayconfirmradius_data as prev
from rtm_prefix_locks import PINS

REG = "98e02dbd6f4b7ad113bd609c27a7633ec85d00bb"
NAMES = ("measure", "seal", "score", "verify", "bound")
ARMS = prev.ARMS
POLICIES = ("half", "threeQuarters", "old")


def file(n, label):
    if n not in range(9732, 9737) or label != NAMES[n - 9732]:
        raise ValueError("Invalid cost-sensitive stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayasymtrust-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9732]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )
