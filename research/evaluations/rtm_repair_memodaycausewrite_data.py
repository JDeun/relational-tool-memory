"""R9617. New rental and garden prompts for the cause-dependent writer."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayselectgain_data as previous
from rtm_prefix_locks import PINS
from rtm_repair_memodayselectgain_data import focus

REG = "3b916800190d198cfbfc96e50096bce42881e9e6"
NAMES = (
    "data",
    "measure",
    "pack",
    "qtrain",
    "gtrain",
    "qwen",
    "gemma",
    "policy",
    "score",
    "verify",
    "cost",
    "check",
)
TRAIN = (*previous.TRAIN, (previous, 9586, 9591))
CONF = (0.93, 0.74, 0.83)
ARMS = (
    "cause",
    "fixed",
    "off",
    "causeX",
    "causeZ",
    "plainX",
    "plainZ",
    "post",
    "noEven",
    "noOdd",
    "pooled",
    "swap",
    "prior",
    "reverse",
    "graded",
    "gradedX",
    "gradedZ",
    "gradedPlainX",
    "gradedPlainZ",
    "gradedPost",
    "pooledX",
    "pooledZ",
    "cache",
    "change",
)
TIMED = (0, 3, 4, 5, 6, 7, 10, 2, 14, 15, 16)


def file(n, label):
    if n not in range(9617, 9629) or label != NAMES[n - 9617]:
        raise ValueError("Invalid cause-specific stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycausewrite-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9617]), PINS[n])


def report():
    from rtm_repair_memodaycausewrite_garden import ROWS as garden
    from rtm_repair_memodaycausewrite_rental import ROWS as rental

    rows = np.asarray(rental + garden)
    questions, reports = focus.flatten(rows)
    for source, n in [(mod, n) for mod, n, _ in TRAIN] + [(focus, 9267)]:
        if any(
            set(rows.flat) & set(v.flat)
            for k, v in source.read(n).items()
            if k.endswith(("questions", "reports"))
        ):
            raise ValueError("Repeated question or report")
    return {
        "run": 9617,
        "registration": REG,
        "sources": [PINS[n] for n in (9267, *(n for _, n, _ in TRAIN))],
        "seed": 961701,
        "layout": "Equipment rental and community gardens, 8 bilingual contexts each. Later four use paraphrased questions. No training histories.",
    }, {"questions": questions, "reports": reports, "index": focus.edges(961701)}


if __name__ == "__main__":
    io.save(file(9617, "data"), *report())
