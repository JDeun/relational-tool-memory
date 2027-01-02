"""R8955. Two known, balanced reference reports per held-out question."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "64c17aaac38614b3da73ab72ac4b70e6bd120807"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = ("plain", "late", "prototype", "internal", "erased", "swapped", "early")


def file(n, label):
    if n not in range(8955, 8962) or NAMES[n - 8955] != label:
        raise ValueError("Unknown paired reference step")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypairedhint-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8955]), PINS[n])


def labels():
    from rtm_repair_memodaynewexit_data import labels as original

    return original()


def report():
    from rtm_repair_memodaynewexit_data import read as previous
    from rtm_repair_memodaypairedhint_first import PAIRS as library
    from rtm_repair_memodaypairedhint_second import PAIRS as planetarium

    base = previous(8948)
    refs = np.array(library + planetarium)
    if (
        refs.shape != (32, 2, 2)
        or len(set(refs.flat)) != 128
        or set(refs.flat).intersection(base["reports"].flat)
    ):
        raise ValueError("References must be distinct from each other and test reports")
    return {
        "run": 8955,
        "registration": REG,
        "sources": [PINS[8948]],
        "layout": "Identical questions and reports, plus two new known reports per question in positive then negative order. No prior decisions.",
    }, {
        k: v
        for k, v in base.items()
        if k.startswith(("qwen_", "gemma_")) or k in ("questions", "reports", "symbols")
    } | {"refs": refs.reshape(64, 2)}


if __name__ == "__main__":
    io.save(file(8955, "data"), *report())
