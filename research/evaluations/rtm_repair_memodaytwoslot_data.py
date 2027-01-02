"""R8904. Two independently addressed source slots, new labels and matched reports."""

from itertools import permutations

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "88f94eab48531aca19156d592f32b8332db0ee9e"
MODELS = ("qwen", "gemma")
NAMES = ("data", "extra", "qwen", "gemma", "policy", "score", "verify")
ARMS = tuple(
    f"{arm}{code}"
    for arm in ("copy", "explicit", "external", "swapped")
    for code in range(4)
) + ("neutral", "observed", "flipped", "restored")


def file(n, label):
    if n not in range(8904, 8911) or NAMES[n - 8904] != label:
        raise ValueError("Invalid source carry study")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytwoslot-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8904]), PINS[n])


def labels():
    from rtm_repair_memodayvalve_data import labels as answer

    return answer()


def assignments(seed):
    rng = np.random.default_rng(seed)
    alphabet = np.asarray(list(permutations("CDEFGHIJKLMNOPQRSTUVWXYZ", 2)))
    return {
        "symbols": alphabet[rng.permutation(len(alphabet))[:32]],
        "donorOrder": rng.permutation([0, 1] * 16),
        "taskOrder": rng.permutation([0, 1] * 16),
    }


def report():
    import rtm_repair_memodayvalve_data as study

    x = study.read(8894)
    return {
        "run": 8904,
        "registration": REG,
        "sources": [PINS[8894]],
        "seed": 890401,
        "layout": "Pair product i and sport i+32. Symbols are in source order. Donor and task order indicate the first symbol and first task in the prefix.",
    }, {k: x[k] for k in ("questions", "reports", "display")} | assignments(890401)


if __name__ == "__main__":
    io.save(file(8904, "data"), *report())
