"""R8887. Question-only controls, without reports or labels."""

import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "0568aa1b60b6180f523799f6e094dfef60811081"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("direct", "off", "copyA", "copyB", "explicitA", "explicitB")


def file(n, label):
    if n not in range(8887, 8894) or NAMES[n - 8887] != label:
        raise ValueError("Invalid source carry study")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayblankreport-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8887]), PINS[n])


def report():
    import rtm_repair_memodaybulletin_data as panel

    x = panel.read(8873)
    return {
        "run": 8887,
        "registration": REG,
        "sources": [PINS[8873]],
        "layout": "Only the questions and report positions from the new panel. Each missing report becomes a single em dash.",
    }, {k: x[k] for k in ("questions", "display")}


if __name__ == "__main__":
    io.save(file(8887, "data"), *report())
