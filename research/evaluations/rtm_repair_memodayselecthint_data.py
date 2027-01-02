"""R8962–63. Post hoc ceilings on the existing two hidden-state interventions."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "b7c1e4194715e23bf59314d164644e0b06e39512"
NAMES = ("score", "verify")


def file(n, label):
    if n not in (8962, 8963) or NAMES[n - 8962] != label:
        raise ValueError("Invalid selection step")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayselecthint-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8962]), PINS[n])
